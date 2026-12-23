// MLMC パイプラインを GPU で一括実行: 分散推定 → S → 割当 → コスト
//
// 入力 (pipe_in.txt): n T / 続いて n×T 個の K サンプル (行 = インデックス)
// 出力 (pipe_out.txt): n 行の V_i / n 行の M_i / 総コスト
//   V_i = 窓 T の不偏分散、C_i = i+1
//   S = Σ √(V_i C_i),  M_i = max(1, ⌈2 ε⁻² √(V_i/C_i) S⌉),  cost = Σ M_i C_i
//
// Julia 側 (experiments/gpu_pipeline.jl) が入力と参照解を作り、照合する。

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err_)); \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                    \
    } while (0)

__global__ void pipeline_kernel(const float *K, int T, int n, float eps,
                                float *V, float *M, float *cost_out) {
    __shared__ float red[256];
    int tid = threadIdx.x;

    for (int i = tid; i < n; i += blockDim.x) {
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < T; ++j) {
            double k = K[i * T + j];
            s1 += k;
            s2 += k * k;
        }
        double m = s1 / T;
        V[i] = (float)((s2 - T * m * m) / (T - 1));
    }
    __syncthreads();

    float local = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) local += sqrtf(V[i] * (float)(i + 1));
    red[tid] = local;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float S = red[0];

    float cost = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float m = 2.0f / (eps * eps) * sqrtf(V[i] / (float)(i + 1)) * S;
        m = fmaxf(1.0f, ceilf(m));
        M[i] = m;
        cost += m * (float)(i + 1);
    }
    red[tid] = cost;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) *cost_out = red[0];
}

int main() {
    FILE *f = std::fopen("pipe_in.txt", "r");
    if (!f) return EXIT_FAILURE;
    int n = 0, T = 0;
    if (std::fscanf(f, "%d %d", &n, &T) != 2) return EXIT_FAILURE;
    std::vector<float> K((size_t)n * T);
    for (size_t i = 0; i < K.size(); ++i) {
        if (std::fscanf(f, "%f", &K[i]) != 1) return EXIT_FAILURE;
    }
    std::fclose(f);
    const float eps = 2e-2f;

    float *dK = nullptr, *dV = nullptr, *dM = nullptr, *dCost = nullptr;
    CUDA_CHECK(cudaMalloc(&dK, sizeof(float) * K.size()));
    CUDA_CHECK(cudaMalloc(&dV, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&dM, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&dCost, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dK, K.data(), sizeof(float) * K.size(),
                          cudaMemcpyHostToDevice));

    pipeline_kernel<<<1, 256>>>(dK, T, n, eps, dV, dM, dCost);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> V(n), M(n);
    float cost = 0.0f;
    CUDA_CHECK(cudaMemcpy(V.data(), dV, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(M.data(), dM, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&cost, dCost, sizeof(float), cudaMemcpyDeviceToHost));

    FILE *o = std::fopen("pipe_out.txt", "w");
    for (int i = 0; i < n; ++i) std::fprintf(o, "%.9g\n", V[i]);
    for (int i = 0; i < n; ++i) std::fprintf(o, "%.9g\n", M[i]);
    std::fprintf(o, "%.9g\n", cost);
    std::fclose(o);

    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dM));
    CUDA_CHECK(cudaFree(dCost));
    return EXIT_SUCCESS;
}
