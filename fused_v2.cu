// Fused attention, step 2: taller query tiles and lazy rescaling.
//
// attention.cu loads every K/V tile once per 32 queries: 16 bytes of HBM traffic
// per query-key pair. Here one block handles R * 32 queries per loaded K/V tile,
// so the traffic per pair drops by R.
//
// Measured on the L40S, the loads were not the bottleneck: in ablate.cu the
// load-only mode takes about 20% of the full kernel's time, and skipping all
// loads after the first tile saves only about 8% (results/NVIDIA_L40S/ablate.txt).
// R = 2 gains 4 to 5% at 8,192 and 16,384 queries; R = 3, and everything at
// 4,096, is slower (fused_v2.txt). One cause is visible in Nsight Compute at
// 8,192: the grid shrinks by R, and with R = 3 its 86 blocks fill 0.61 waves of
// the 142 SMs, against 1.80 waves with R = 1 (ncu_fused_r1.txt, ncu_fused_r3.txt).
//
//   R     query rows per thread (block = R * 32 queries x 32 keys)
//   LAZY  recompute the rescale factor exp(m_old - m_new) only when the max moved
//
// Build: nvcc -O3 fused_v2.cu -o fused_v2
// Run:   ./fused_v2 [N ...]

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

// Shared memory: R * 8 KB (Q) + 8.1 KB (K) + 8 KB (V) + 4 KB (P).
// The 48 KB per-block limit allows R <= 3.
template <int R, bool LAZY>
__global__ void fused_kernel(const float* Q, const float* K, const float* V, float* O,
                             int N, int M, float scale) {
    __shared__ float Qs[R * T][D];
    __shared__ float Ks[T][D + 1];  // +1 pad: no bank conflicts when a warp reads Ks[x][c]
    __shared__ float Vs[T][D];
    __shared__ float Ps[T][T];      // reused for each of the R row groups

    const int x = threadIdx.x, y = threadIdx.y;
    const int i0 = blockIdx.x * (R * T) + y;  // this thread's rows: i0, i0 + T, ...

    for (int r = 0; r < R; ++r) {
        const int i = i0 + r * T;
        for (int c = x; c < D; c += T)
            Qs[r * T + y][c] = (i < N) ? Q[(size_t)i * D + c] : 0.0f;
    }

    float m[R], l[R], o0[R], o1[R];
    for (int r = 0; r < R; ++r) { m[r] = -INFINITY; l[r] = 0.0f; o0[r] = 0.0f; o1[r] = 0.0f; }

    for (int t0 = 0; t0 < M; t0 += T) {
        const int kr = t0 + y;
        for (int c = x; c < D; c += T) {
            Ks[y][c] = (kr < M) ? K[(size_t)kr * D + c] : 0.0f;
            Vs[y][c] = (kr < M) ? V[(size_t)kr * D + c] : 0.0f;
        }
        __syncthreads();

        for (int r = 0; r < R; ++r) {
            float s = 0.0f;
            for (int c = 0; c < D; ++c) s += Qs[r * T + y][c] * Ks[x][c];
            s = (t0 + x < M) ? s * scale : -INFINITY;

            float tm = s;
            for (int off = T / 2; off > 0; off >>= 1)
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
            const float m_new = fmaxf(m[r], tm);

            const float p = expf(s - m_new);
            float ps = p;
            for (int off = T / 2; off > 0; off >>= 1)
                ps += __shfl_xor_sync(0xffffffffu, ps, off);

            // m is identical across the warp, so this branch never diverges
            if (!LAZY || m_new != m[r]) {
                const float alpha = expf(m[r] - m_new);
                l[r] *= alpha;
                o0[r] *= alpha;
                o1[r] *= alpha;
                m[r] = m_new;
            }
            l[r] += ps;

            Ps[y][x] = p;
            __syncwarp();
            float a0 = o0[r], a1 = o1[r];
            for (int k = 0; k < T; ++k) {
                const float pk = Ps[y][k];
                a0 += pk * Vs[k][x];
                a1 += pk * Vs[k][x + T];
            }
            o0[r] = a0;
            o1[r] = a1;
            __syncwarp();  // the warp is done with Ps[y][*] before the next row group overwrites it
        }
        __syncthreads();
    }

    for (int r = 0; r < R; ++r) {
        const int i = i0 + r * T;
        if (i < N) {
            O[(size_t)i * D + x] = o0[r] / l[r];
            O[(size_t)i * D + x + T] = o1[r] / l[r];
        }
    }
}

// ------------------------------------------------------------------------ host
static void reference_row(const std::vector<float>& Q, const std::vector<float>& K,
                          const std::vector<float>& V, int M, int i, double scale, double* out) {
    std::vector<double> s(M);
    double mx = -INFINITY;
    for (int j = 0; j < M; ++j) {
        double a = 0;
        for (int c = 0; c < D; ++c) a += (double)Q[(size_t)i * D + c] * K[(size_t)j * D + c];
        s[j] = a * scale;
        mx = std::max(mx, s[j]);
    }
    double sum = 0;
    for (int c = 0; c < D; ++c) out[c] = 0;
    for (int j = 0; j < M; ++j) {
        const double p = exp(s[j] - mx);
        sum += p;
        for (int c = 0; c < D; ++c) out[c] += p * V[(size_t)j * D + c];
    }
    for (int c = 0; c < D; ++c) out[c] /= sum;
}

struct Data {
    int N;
    std::vector<float> hQ, hK, hV, hO;
    std::vector<double> ref;  // reference rows, computed once per N
    std::vector<int> rows;
    float *dQ, *dK, *dV, *dO;
};

template <int R, bool LAZY>
static void bench(Data& d, int reps, float base_ms) {
    const int N = d.N;
    const float scale = 1.0f / sqrtf((float)D);
    const size_t vec = (size_t)N * D * sizeof(float);
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaMemset(d.dO, 0, vec));
    float best = 1e30f, ms;
    for (int r = 0; r <= reps; ++r) {
        CUDA_CHECK(cudaEventRecord(a));
        fused_kernel<R, LAZY><<<(N + R * T - 1) / (R * T), dim3(T, T)>>>(
            d.dQ, d.dK, d.dV, d.dO, N, N, scale);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (r > 0) best = std::min(best, ms);  // r == 0 is warm-up
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    CUDA_CHECK(cudaMemcpy(d.hO.data(), d.dO, vec, cudaMemcpyDeviceToHost));
    double err = 0;
    for (size_t k = 0; k < d.rows.size(); ++k)
        for (int c = 0; c < D; ++c) {
            const double e = fabs(d.ref[k * D + c] - d.hO[(size_t)d.rows[k] * D + c]);
            if (!(e <= err)) err = e;
        }
    printf("  R=%d (%3d queries/block) lazy=%d | %8.1f ms | x%.2f vs R=1 | err %.1e\n",
           R, R * T, (int)LAZY, best, base_ms > 0 ? base_ms / best : 1.0, err);
}

template <int R, bool LAZY>
static float time_only(Data& d, int reps) {
    const float scale = 1.0f / sqrtf((float)D);
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    float best = 1e30f, ms;
    for (int r = 0; r <= reps; ++r) {
        CUDA_CHECK(cudaEventRecord(a));
        fused_kernel<R, LAZY><<<(d.N + R * T - 1) / (R * T), dim3(T, T)>>>(
            d.dQ, d.dK, d.dV, d.dO, d.N, d.N, scale);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (r > 0) best = std::min(best, ms);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    return best;
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int a = 1; a < argc; ++a) sizes.push_back(atoi(argv[a]));
    if (sizes.empty()) sizes = {4096, 8192, 16384};

    for (int N : sizes) {
        Data d;
        d.N = N;
        const size_t n = (size_t)N * D, vec = n * sizeof(float);
        d.hQ.resize(n); d.hK.resize(n); d.hV.resize(n); d.hO.resize(n);
        srand(1234);
        for (auto& v : d.hQ) v = rand() / (float)RAND_MAX - 0.5f;
        for (auto& v : d.hK) v = rand() / (float)RAND_MAX - 0.5f;
        for (auto& v : d.hV) v = rand() / (float)RAND_MAX - 0.5f;
        CUDA_CHECK(cudaMalloc(&d.dQ, vec)); CUDA_CHECK(cudaMalloc(&d.dK, vec));
        CUDA_CHECK(cudaMalloc(&d.dV, vec)); CUDA_CHECK(cudaMalloc(&d.dO, vec));
        CUDA_CHECK(cudaMemcpy(d.dQ, d.hQ.data(), vec, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.dK, d.hK.data(), vec, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.dV, d.hV.data(), vec, cudaMemcpyHostToDevice));

        // 48 reference rows spread over the sequence, including the last ones
        const int samples = std::min(N, 48);
        d.ref.resize((size_t)samples * D);
        for (int k = 0; k < samples; ++k) {
            d.rows.push_back((int)((long long)k * (N - 1) / std::max(samples - 1, 1)));
            reference_row(d.hQ, d.hK, d.hV, N, d.rows[k], 1.0 / sqrt((double)D), &d.ref[(size_t)k * D]);
        }

        const int reps = N <= 8192 ? 4 : 2;
        printf("N=%d\n", N);
        const float base = time_only<1, false>(d, reps);
        bench<1, false>(d, reps, base);
        bench<1, true>(d, reps, base);
        bench<2, false>(d, reps, base);
        bench<2, true>(d, reps, base);
        bench<3, false>(d, reps, base);
        bench<3, true>(d, reps, base);

        cudaFree(d.dQ); cudaFree(d.dK); cudaFree(d.dV); cudaFree(d.dO);
    }
    return 0;
}
