// MLMC (Multilevel Monte Carlo) のトイデモ - CUDA
//
// 推定対象: I = E[exp(∫₀¹ W_t dt)]   (W: 標準ブラウン運動)
// 解析値: exp(1/6)   (∫₀¹ W_t dt ~ N(0, 1/3) より)
//
// レベル l: [0,1] を n = 2^l ステップに離散化した左 Riemann 和で ∫W dt を近似
//   P_l = exp(Σ_{k=0}^{n-1} W_k h),  h = 1/n
// 差分: Δ_l = P_l - P_{l-1}
//   隣接レベルが同じブラウン運動の細分を共有する = Brownian bridge カップリング。
//
// レンダリングとの対応: レベル = 時間方向のサンプリング密度とみなせば、
// モーションブラーや被積分関数の離散化に MLMC を適用する形になる。
// 各レベルのコスト C_l = 2^l は「パス 1 本あたりのステップ数」。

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

__device__ __forceinline__ unsigned int xorshift(unsigned int &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float u01(unsigned int &s) {
    return static_cast<float>(xorshift(s) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float normal(unsigned int &s) {
    float u1 = fmaxf(u01(s), 1e-7f);
    float u2 = u01(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

// レベル l の差分 Δ_l = P_l - P_{l-1} を 1 サンプル計算する
__global__ void delta_kernel(int level, int samples, double *sum, double *sumsq,
                             unsigned int seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= samples) return;

    unsigned int s = static_cast<unsigned int>(tid) * 2654435761u ^
                     static_cast<unsigned int>(level + 1) * 0x9E3779B9u ^ seed;
    if (s == 0u) s = 1u;

    const int n = 1 << level;
    const float h = 1.0f / static_cast<float>(n);
    const float sqh = sqrtf(h);

    float w = 0.0f;       // W_k
    float fine = 0.0f;   // n ステップの左 Riemann 和
    float coarse = 0.0f; // n/2 ステップの左 Riemann 和 (偶数点のみ)
    for (int k = 0; k < n; ++k) {
        fine += w * h;
        if ((k & 1) == 0) coarse += w * (2.0f * h);
        w += normal(s) * sqh;
    }

    const double d = static_cast<double>(expf(fine) - (level == 0 ? 0.0f : expf(coarse)));
    atomicAdd(sum, d);
    atomicAdd(sumsq, d * d);
}

// レベル l の推定値 P_l を 1 サンプル計算する (素朴な MC との比較用)
__global__ void plain_kernel(int level, int samples, double *sum, double *sumsq,
                             unsigned int seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= samples) return;

    unsigned int s = static_cast<unsigned int>(tid) * 2654435761u ^ 0x85EBCA6Bu ^ seed;
    if (s == 0u) s = 1u;

    const int n = 1 << level;
    const float h = 1.0f / static_cast<float>(n);
    const float sqh = sqrtf(h);

    float w = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n; ++k) {
        acc += w * h;
        w += normal(s) * sqh;
    }

    const double v = static_cast<double>(expf(acc));
    atomicAdd(sum, v);
    atomicAdd(sumsq, v * v);
}

using KernelFn = void (*)(int, int, double *, double *, unsigned int);

// カーネルを samples 個実行し、平均と不偏分散を返す
static void run_kernel(KernelFn kernel, int level, long long samples, unsigned int seed,
                       double &mean, double &var) {
    double *dsum = nullptr;
    double *dsq = nullptr;
    CUDA_CHECK(cudaMalloc(&dsum, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dsq, sizeof(double)));
    CUDA_CHECK(cudaMemset(dsum, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(dsq, 0, sizeof(double)));

    const int threads = 256;
    const long long blocks = (samples + threads - 1) / threads;
    kernel<<<static_cast<unsigned int>(blocks), threads>>>(
        level, static_cast<int>(samples), dsum, dsq, seed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double hsum = 0.0;
    double hsq = 0.0;
    CUDA_CHECK(cudaMemcpy(&hsum, dsum, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hsq, dsq, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dsum));
    CUDA_CHECK(cudaFree(dsq));

    mean = hsum / static_cast<double>(samples);
    var = samples > 1
              ? (hsq / static_cast<double>(samples) - mean * mean) *
                    static_cast<double>(samples) / static_cast<double>(samples - 1)
              : 0.0;
}

int main() {
    const int L = 12;      // 最大レベル
    const int pilot = 1 << 12;
    const double eps = 1e-3;
    const double analytic = std::exp(1.0 / 6.0);

    std::printf("MLMC demo: I = E[exp(∫ W dt)], 解析値 = %.6f\n", analytic);
    std::printf("目標 RMSE ε = %.0e, 最大レベル L = %d\n\n", eps, L);

    // 1. パイロット実行でレベルごとの分散 V_l を推定
    std::vector<double> V(L + 1), C(L + 1), M(L + 1);
    for (int l = 0; l <= L; ++l) {
        double mean = 0.0;
        double var = 0.0;
        run_kernel(delta_kernel, l, pilot, 1234u + static_cast<unsigned int>(l), mean, var);
        V[l] = var;
        C[l] = static_cast<double>(1 << l); // コストモデル: ステップ数
    }

    // 2. 最適サンプル数 M_l = 2 ε^{-2} √(V_l / C_l) Σ_k √(V_k C_k)
    double S = 0.0;
    for (int l = 0; l <= L; ++l) S += std::sqrt(V[l] * C[l]);

    double total_cost = 0.0;
    for (int l = 0; l <= L; ++l) {
        M[l] = std::ceil(2.0 / (eps * eps) * std::sqrt(V[l] / C[l]) * S);
        // 分散 0 のレベルでも期待値の寄与はあるので最低 1 サンプルは実行する
        if (M[l] < 1.0) M[l] = 1.0;
        total_cost += M[l] * C[l];
    }

    std::printf("%3s %12s %10s %14s\n", "l", "V_l", "C_l", "M_l");
    for (int l = 0; l <= L; ++l) {
        std::printf("%3d %12.4e %10.0f %14.0f\n", l, V[l], C[l], M[l]);
    }
    std::printf("\n総コスト (ステップ数) = %.3e\n", total_cost);

    // 3. 本番: 割り当てに従って MLMC 推定
    double est = 0.0;
    double var_est = 0.0;
    for (int l = 0; l <= L; ++l) {
        if (M[l] <= 0) continue;
        double mean = 0.0;
        double var = 0.0;
        run_kernel(delta_kernel, l, static_cast<long long>(M[l]),
                   9876u + static_cast<unsigned int>(l), mean, var);
        est += mean;
        var_est += var / M[l];
    }
    const double rmse = std::sqrt(var_est);
    std::printf("MLMC 推定値 = %.6f (誤差 %.2e, RMSE %.2e)\n", est,
                std::abs(est - analytic), rmse);

    // 4. 同じ総コストでの素朴な MC (レベル L 固定)
    const double plain_samples = total_cost / C[L];
    double pm = 0.0;
    double pv = 0.0;
    run_kernel(plain_kernel, L, pilot, 555u, pm, pv);
    std::printf("素朴な MC: サンプル数 %.3e, 分散 %.3e → RMSE %.2e\n", plain_samples, pv,
                std::sqrt(pv / plain_samples));
    std::printf("(素朴な MC の平均 = %.6f ± %.2e)\n", pm,
                std::sqrt(pv / static_cast<double>(pilot)));
    return 0;
}
