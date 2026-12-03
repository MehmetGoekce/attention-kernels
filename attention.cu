// Single-head attention O = softmax(Q K^T / sqrt(D)) V, two ways:
//   baseline: three kernels, S and P are materialized in GPU main memory (HBM)
//   fused:    one kernel, tiles + online softmax, S and P never leave shared memory
// Both use the same tile size and the same inner loops, so the difference is
// the round trips through HBM, not the quality of the arithmetic.
//
// Build: nvcc -O3 attention.cu -o attention
// Run:   ./attention [N ...]        (default: 1024 2048 4096 8192 16384 32768)
//        INPLACE=1 ./attention ...  (baseline overwrites S with P: half the memory)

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

#define T 32            // tile: 32 queries x 32 keys per block
#define D 64            // head dimension; each thread owns D / T = 2 output columns
#define SM_THREADS 256  // threads per row in the baseline softmax

// With blockDim = (T, T) and T = 32, the 32 threads that share threadIdx.y form
// one warp. So one warp = one query row, and row reductions are warp shuffles.

// ---------------------------------------------------------------- baseline 1/3
// S = scale * Q K^T, written to HBM (N x M floats)
__global__ void scores_kernel(const float* Q, const float* K, float* S,
                              int N, int M, float scale) {
    __shared__ float Qs[T][D];
    __shared__ float Ks[T][D + 1];  // +1 pad: a warp reading Ks[x][c] hits 32 different banks

    const int x = threadIdx.x, y = threadIdx.y;
    const int i = blockIdx.y * T + y;  // query row
    const int j = blockIdx.x * T + x;  // key row
    const int kr = blockIdx.x * T + y; // key row this thread helps to load

    for (int c = x; c < D; c += T) {
        Qs[y][c] = (i < N) ? Q[(size_t)i * D + c] : 0.0f;
        Ks[y][c] = (kr < M) ? K[(size_t)kr * D + c] : 0.0f;
    }
    __syncthreads();

    float s = 0.0f;
    for (int c = 0; c < D; ++c) s += Qs[y][c] * Ks[x][c];

    if (i < N && j < M) S[(size_t)i * M + j] = s * scale;
}

// ---------------------------------------------------------------- baseline 2/3
// P = exp(S - rowmax), unnormalized; row sums go to L. One block per row.
// Reads S twice (max, then exp) and writes P once.
__global__ void softmax_kernel(const float* S, float* P, float* L, int M) {
    __shared__ float red[SM_THREADS];

    const int t = threadIdx.x;
    const float* s = S + (size_t)blockIdx.x * M;
    float* p = P + (size_t)blockIdx.x * M;

    float m = -INFINITY;
    for (int j = t; j < M; j += SM_THREADS) m = fmaxf(m, s[j]);
    red[t] = m;
    __syncthreads();
    for (int w = SM_THREADS / 2; w > 0; w >>= 1) {
        if (t < w) red[t] = fmaxf(red[t], red[t + w]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();  // everyone has read red[0] before it is reused

    float sum = 0.0f;
    for (int j = t; j < M; j += SM_THREADS) {
        const float e = expf(s[j] - m);
        p[j] = e;
        sum += e;
    }
    red[t] = sum;
    __syncthreads();
    for (int w = SM_THREADS / 2; w > 0; w >>= 1) {
        if (t < w) red[t] += red[t + w];
        __syncthreads();
    }
    if (t == 0) L[blockIdx.x] = red[0];
}

// ---------------------------------------------------------------- baseline 3/3
// O = (P V) / L, reads P back from HBM
__global__ void pv_kernel(const float* P, const float* V, const float* L, float* O,
                          int N, int M) {
    __shared__ float Ps[T][T];
    __shared__ float Vs[T][D];

    const int x = threadIdx.x, y = threadIdx.y;
    const int i = blockIdx.x * T + y;
    float o0 = 0.0f, o1 = 0.0f;  // output columns x and x + T, kept in registers

    for (int t0 = 0; t0 < M; t0 += T) {
        const int j = t0 + x, vr = t0 + y;
        Ps[y][x] = (i < N && j < M) ? P[(size_t)i * M + j] : 0.0f;
        for (int c = x; c < D; c += T)
            Vs[y][c] = (vr < M) ? V[(size_t)vr * D + c] : 0.0f;
        __syncthreads();

        for (int k = 0; k < T; ++k) {
            const float p = Ps[y][k];
            o0 += p * Vs[k][x];
            o1 += p * Vs[k][x + T];
        }
        __syncthreads();
    }

    if (i < N) {
        const float inv = 1.0f / L[i];
        O[(size_t)i * D + x] = o0 * inv;
        O[(size_t)i * D + x + T] = o1 * inv;
    }
}

// ----------------------------------------------------------------------- fused
// Same loops as above in one kernel. Per key tile: scores, online softmax
// (running max m, running sum l), accumulate P V. Nothing N x M is stored.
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

    float m = -INFINITY, l = 0.0f;  // identical in all 32 threads of the row's warp
    float o0 = 0.0f, o1 = 0.0f;

    for (int t0 = 0; t0 < M; t0 += T) {
        const int r = t0 + y;
        for (int c = x; c < D; c += T) {
            Ks[y][c] = (r < M) ? K[(size_t)r * D + c] : 0.0f;
            Vs[y][c] = (r < M) ? V[(size_t)r * D + c] : 0.0f;
        }
        __syncthreads();

        float s = 0.0f;
        for (int c = 0; c < D; ++c) s += Qs[y][c] * Ks[x][c];
        s = (t0 + x < M) ? s * scale : -INFINITY;

        // row max over this tile, then the new running max
        float tm = s;
        for (int off = T / 2; off > 0; off >>= 1)
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
        const float m_new = fmaxf(m, tm);

        const float p = expf(s - m_new);
        float ps = p;
        for (int off = T / 2; off > 0; off >>= 1)
            ps += __shfl_xor_sync(0xffffffffu, ps, off);

        // rescale what was accumulated under the old max
        const float alpha = expf(m - m_new);  // 0 in the first iteration
        l = l * alpha + ps;
        o0 *= alpha;
        o1 *= alpha;
        m = m_new;

        Ps[y][x] = p;
        __syncwarp();  // Ps[y][*] is only read by this row's own warp

        for (int k = 0; k < T; ++k) {
            const float pk = Ps[y][k];
            o0 += pk * Vs[k][x];
            o1 += pk * Vs[k][x + T];
        }
        __syncthreads();
    }

    if (i < N) {
        O[(size_t)i * D + x] = o0 / l;
        O[(size_t)i * D + x + T] = o1 / l;
    }
}

// ------------------------------------------------------------------------ host
static double free_mb() {
    size_t f, t;
    CUDA_CHECK(cudaMemGetInfo(&f, &t));
    return f / 1048576.0;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { CUDA_CHECK(cudaEventRecord(a)); }
    float stop() {
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

// double-precision reference for one query row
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

static double max_err_vs_reference(const std::vector<float>& O, const std::vector<float>& Q,
                                   const std::vector<float>& K, const std::vector<float>& V,
                                   int N, double scale) {
    const int samples = std::min(N, 48);
    double ref[D], err = 0;
    for (int k = 0; k < samples; ++k) {
        const int i = (int)((long long)k * (N - 1) / std::max(samples - 1, 1));
        reference_row(Q, K, V, N, i, scale, ref);
        for (int c = 0; c < D; ++c) {
            const double d = fabs(ref[c] - O[(size_t)i * D + c]);
            if (!(d <= err)) err = d;  // also catches NaN
        }
    }
    return err;
}

static float best_of(int reps, const std::vector<float>& v) {
    return *std::min_element(v.begin() + (reps > 1 ? 1 : 0), v.end());  // skip warm-up
}

static void run(int N, float qscale, bool inplace) {
    const int M = N;
    const float scale = 1.0f / sqrtf((float)D);
    const size_t vec = (size_t)N * D * sizeof(float);
    const size_t mat = (size_t)N * M * sizeof(float);
    const int reps = N <= 8192 ? 5 : 2;

    std::vector<float> hQ((size_t)N * D), hK((size_t)N * D), hV((size_t)N * D);
    std::vector<float> hOf((size_t)N * D), hOb((size_t)N * D);
    srand(1234);
    for (auto& v : hQ) v = qscale * (rand() / (float)RAND_MAX - 0.5f);
    for (auto& v : hK) v = rand() / (float)RAND_MAX - 0.5f;
    for (auto& v : hV) v = rand() / (float)RAND_MAX - 0.5f;

    float *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, vec)); CUDA_CHECK(cudaMalloc(&dK, vec));
    CUDA_CHECK(cudaMalloc(&dV, vec)); CUDA_CHECK(cudaMalloc(&dO, vec));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), vec, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), vec, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), vec, cudaMemcpyHostToDevice));

    const dim3 block(T, T);
    const int tiles = (N + T - 1) / T;
    Timer tm;

    // fused
    std::vector<float> tf;
    for (int r = 0; r < reps; ++r) {
        tm.start();
        fused_kernel<<<tiles, block>>>(dQ, dK, dV, dO, N, M, scale);
        CUDA_CHECK(cudaGetLastError());
        tf.push_back(tm.stop());
    }
    CUDA_CHECK(cudaMemcpy(hOf.data(), dO, vec, cudaMemcpyDeviceToHost));
    const double err_f = max_err_vs_reference(hOf, hQ, hK, hV, N, scale);

    // baseline
    const double free_before = free_mb();
    const double need_mb = (inplace ? 1 : 2) * (mat / 1048576.0);
    float *dS = nullptr, *dP = nullptr, *dL = nullptr;
    bool ok = cudaMalloc(&dS, mat) == cudaSuccess;
    if (ok && !inplace) ok = cudaMalloc(&dP, mat) == cudaSuccess;
    if (ok && inplace) dP = dS;
    cudaGetLastError();  // clear a failed allocation

    printf("N=%6d  pairs=%7.1fM | fused %9.1f ms  err %.1e | ",
           N, (double)N * M / 1e6, best_of(reps, tf), err_f);

    if (!ok) {
        printf("baseline OUT OF MEMORY (needs %.0f MB for S%s, %.0f MB free)\n",
               need_mb, inplace ? "" : "+P", free_before);
    } else {
        CUDA_CHECK(cudaMalloc(&dL, (size_t)N * sizeof(float)));
        std::vector<float> t1, t2, t3, tt;
        for (int r = 0; r < reps; ++r) {
            tm.start();
            scores_kernel<<<dim3(tiles, tiles), block>>>(dQ, dK, dS, N, M, scale);
            CUDA_CHECK(cudaGetLastError());
            const float a = tm.stop();
            tm.start();
            softmax_kernel<<<N, SM_THREADS>>>(dS, dP, dL, M);
            CUDA_CHECK(cudaGetLastError());
            const float b = tm.stop();
            tm.start();
            pv_kernel<<<tiles, block>>>(dP, dV, dL, dO, N, M);
            CUDA_CHECK(cudaGetLastError());
            const float c = tm.stop();
            t1.push_back(a); t2.push_back(b); t3.push_back(c); tt.push_back(a + b + c);
        }
        CUDA_CHECK(cudaMemcpy(hOb.data(), dO, vec, cudaMemcpyDeviceToHost));
        const double err_b = max_err_vs_reference(hOb, hQ, hK, hV, N, scale);
        double diff = 0;
        for (size_t k = 0; k < hOf.size(); ++k) {
            const double d = fabs((double)hOf[k] - hOb[k]);
            if (!(d <= diff)) diff = d;
        }
        const float tb = best_of(reps, tt);
        printf("baseline %9.1f ms (S %.1f, softmax %.1f, PV %.1f)  err %.1e | "
               "x%.2f | extra mem %.0f MB | fused-vs-baseline %.1e\n",
               tb, best_of(reps, t1), best_of(reps, t2), best_of(reps, t3), err_b,
               tb / best_of(reps, tf), need_mb, diff);
    }

    if (dS) cudaFree(dS);
    if (dP && dP != dS) cudaFree(dP);
    if (dL) cudaFree(dL);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int a = 1; a < argc; ++a) sizes.push_back(atoi(argv[a]));
    if (sizes.empty()) sizes = {1024, 2048, 4096, 8192, 16384, 32768};
    const bool inplace = getenv("INPLACE") != nullptr;
    const float qscale = getenv("QSCALE") ? (float)atof(getenv("QSCALE")) : 1.0f;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s, %.0f MB free of %.0f MB, D=%d, tile=%d, baseline %s, qscale=%g\n",
           prop.name, free_mb(), prop.totalGlobalMem / 1048576.0, D, T,
           inplace ? "in-place (S only)" : "S+P", qscale);

    for (int N : sizes) run(N, qscale, inplace);
    return 0;
}
