// Ablation of fused_kernel from attention.cu: where does the time go?
// Instead of reading hardware counters, this switches parts of the kernel off
// and times what is left. Nsight Compute reports for the same kernel (as
// fused_v2 with R = 1) are in results/NVIDIA_L40S/ncu_fused_r1.txt.
//
//   LOAD    tiles HBM -> shared memory only
//   SCORES  + Q K^T dot products (64 multiply-adds per pair)
//   SOFTMAX + warp reductions, exp, running max/sum
//   FULL    + P V accumulation (64 multiply-adds per pair) = the real kernel
//   PV      LOAD + P V only (p fixed), no scores
//   NOLOAD  FULL, but only the first K/V tile is ever loaded
//
// Build: nvcc -O3 ablate.cu -o ablate
// Run:   ./ablate [N ...]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

// Abort with file, line and message if a CUDA runtime call fails.
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        const cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                           \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call,  \
                    cudaGetErrorString(err_));                               \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define T 32
#define D 64

enum { LOAD, SCORES, SOFTMAX, FULL, PV, NOLOAD };

template <int MODE>
__global__ void fused_kernel(const float* Q, const float* K, const float* V, float* O,
                             int N, int M, float scale) {
    __shared__ float Qs[T][D];
    __shared__ float Ks[T][D + 1];
    __shared__ float Vs[T][D];
    __shared__ float Ps[T][T];

    const int x = threadIdx.x, y = threadIdx.y;
    const int i = blockIdx.x * T + y;

    for (int c = x; c < D; c += T)
        Qs[y][c] = (i < N) ? Q[(size_t)i * D + c] : 0.0f;

    float m = -INFINITY, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int t0 = 0; t0 < M; t0 += T) {
        const int r = t0 + y;
        // NOLOAD: the full kernel, but it keeps computing on the first tile.
        // Upper bound for what cheaper loading can save.
        if (MODE != NOLOAD || t0 == 0)
        for (int c = x; c < D; c += T) {
            Ks[y][c] = (r < M) ? K[(size_t)r * D + c] : 0.0f;
            Vs[y][c] = (r < M) ? V[(size_t)r * D + c] : 0.0f;
        }
        __syncthreads();

        // One read of each tile in every mode. Without it the compiler drops the
        // loads of a tile that the mode never uses, and the modes stop being comparable.
        if (MODE != FULL && MODE != NOLOAD) o1 += Ks[x][y] + Vs[x][y];

        if (MODE == LOAD) {
            l = 1.0f;
        } else if (MODE == PV) {
            const float pk = 1.0f / M;
            for (int k = 0; k < T; ++k) {
                o0 += pk * Vs[k][x];
                o1 += pk * Vs[k][x + T];
            }
            l = 1.0f;
        } else {
            float s = 0.0f;
            for (int c = 0; c < D; ++c) s += Qs[y][c] * Ks[x][c];
            s = (t0 + x < M) ? s * scale : -INFINITY;

            if (MODE == SCORES) {
                o0 += s;
                l = 1.0f;
            } else {
                float tm = s;
                for (int off = T / 2; off > 0; off >>= 1)
                    tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
                const float m_new = fmaxf(m, tm);

                const float p = expf(s - m_new);
                float ps = p;
                for (int off = T / 2; off > 0; off >>= 1)
                    ps += __shfl_xor_sync(0xffffffffu, ps, off);

                const float alpha = expf(m - m_new);
                l = l * alpha + ps;
                o0 *= alpha;
                o1 *= alpha;
                m = m_new;

                if (MODE == SOFTMAX) {
                    o0 += p;
                } else {
                    Ps[y][x] = p;
                    __syncwarp();
                    for (int k = 0; k < T; ++k) {
                        const float pk = Ps[y][k];
                        o0 += pk * Vs[k][x];
                        o1 += pk * Vs[k][x + T];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (i < N) {
        O[(size_t)i * D + x] = o0 / l;
        O[(size_t)i * D + x + T] = o1 / l;
    }
}

template <int MODE>
static float time_mode(const float* dQ, const float* dK, const float* dV, float* dO,
                       int N, int reps) {
    const float scale = 1.0f / sqrtf((float)D);
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    float best = 1e30f, ms;
    for (int r = 0; r <= reps; ++r) {
        CUDA_CHECK(cudaEventRecord(a));
        fused_kernel<MODE><<<(N + T - 1) / T, dim3(T, T)>>>(dQ, dK, dV, dO, N, N, scale);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (r > 0) best = std::min(best, ms);  // r == 0 is warm-up
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    return best;
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int a = 1; a < argc; ++a) sizes.push_back(atoi(argv[a]));
    if (sizes.empty()) sizes = {4096, 8192};

    printf("%6s | %9s %9s %9s %9s | %9s | GFLOP/s full\n",
           "N", "LOAD", "SCORES", "SOFTMAX", "FULL", "PV only");
    for (int N : sizes) {
        const size_t vec = (size_t)N * D * sizeof(float);
        std::vector<float> h((size_t)N * D);
        srand(1234);
        float *dQ, *dK, *dV, *dO;
        CUDA_CHECK(cudaMalloc(&dQ, vec)); CUDA_CHECK(cudaMalloc(&dK, vec));
        CUDA_CHECK(cudaMalloc(&dV, vec)); CUDA_CHECK(cudaMalloc(&dO, vec));
        for (float* d : {dQ, dK, dV}) {
            for (auto& v : h) v = rand() / (float)RAND_MAX - 0.5f;
            CUDA_CHECK(cudaMemcpy(d, h.data(), vec, cudaMemcpyHostToDevice));
        }
        const int reps = N <= 8192 ? 4 : 2;
        const float tl = time_mode<LOAD>(dQ, dK, dV, dO, N, reps);
        const float ts = time_mode<SCORES>(dQ, dK, dV, dO, N, reps);
        const float tx = time_mode<SOFTMAX>(dQ, dK, dV, dO, N, reps);
        const float tf = time_mode<FULL>(dQ, dK, dV, dO, N, reps);
        const float tp = time_mode<PV>(dQ, dK, dV, dO, N, reps);
        const float tn = time_mode<NOLOAD>(dQ, dK, dV, dO, N, reps);
        // 2 * D multiply-adds per pair, 2 flops each
        const double gflops = (double)N * N * 4.0 * D / (tf * 1e-3) / 1e9;
        printf("%6d | %7.1f ms %7.1f ms %7.1f ms %7.1f ms | %7.1f ms | %.0f | full without loading: %.1f ms\n",
               N, tl, ts, tx, tf, tp, gflops, tn);
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }
    return 0;
}
