// MLMC のサンプル割当を GPU で計算する
//
// 入力 (alloc_in.txt): n eps / 続いて n 行 "V_i C_i"
// 出力 (alloc_out.txt): n 行の M_i / 最後に総コスト
//   S = Σ √(V_i C_i),  M_i = max(1, ⌈2 ε⁻² √(V_i/C_i) S⌉,  cost = Σ M_i C_i
//
// Julia 側 (experiments/gpu_alloc.jl) が入力と参照解を作り、照合する。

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

__global__ void alloc_kernel(const float *V, const float *C, int n, float eps,
                             float *M, float *cost_out) {
    __shared__ float red[256];
    int tid = threadIdx.x;

    float local = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) local += sqrtf(V[i] * C[i]);
    red[tid] = local;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float S = red[0];

    float cost = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float m = 2.0f / (eps * eps) * sqrtf(V[i] / C[i]) * S;
        m = fmaxf(1.0f, ceilf(m));
        M[i] = m;
        cost += m * C[i];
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
    FILE *f = std::fopen("alloc_in.txt", "r");
    if (!f) {
        std::fprintf(stderr, "alloc_in.txt がない\n");
        return EXIT_FAILURE;
    }
    int n = 0;
    float eps = 0.0f;
    if (std::fscanf(f, "%d %f", &n, &eps) != 2) return EXIT_FAILURE;
    std::vector<float> V(n), C(n);
    for (int i = 0; i < n; ++i) {
        if (std::fscanf(f, "%f %f", &V[i], &C[i]) != 2) return EXIT_FAILURE;
    }
    std::fclose(f);

    float *dV = nullptr, *dC = nullptr, *dM = nullptr, *dCost = nullptr;
    CUDA_CHECK(cudaMalloc(&dV, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&dC, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&dM, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&dCost, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dV, V.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dC, C.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    alloc_kernel<<<1, 256>>>(dV, dC, n, eps, dM, dCost);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> M(n);
    float cost = 0.0f;
    CUDA_CHECK(cudaMemcpy(M.data(), dM, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&cost, dCost, sizeof(float), cudaMemcpyDeviceToHost));

    FILE *o = std::fopen("alloc_out.txt", "w");
    for (int i = 0; i < n; ++i) std::fprintf(o, "%.9g\n", M[i]);
    std::fprintf(o, "%.9g\n", cost);
    std::fclose(o);

    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dM));
    CUDA_CHECK(cudaFree(dCost));
    return EXIT_SUCCESS;
}
