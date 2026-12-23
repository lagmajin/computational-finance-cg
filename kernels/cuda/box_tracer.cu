// 箱型シーンのパストレーサ - CUDA 版
//
// シーン (src/path_tracer.jl と同じ):
//   [-1,1]^3 の箱。x=±1, y=±1, z=-1 が拡散壁 (albedo ρ)、z=+1 は開いていて
//   一様環境光 Le が見える。カメラは内部の (0,0,0.9) から -z 方向を見る。
//
// delta_kernel: レベル l の差分 Δ_l = ρ^{l+1} Le · 1{バウンス l+1 で逃げる}
// plain_kernel: バウンス数 L+1 で打ち切った単一レベルの推定値 P_L
//
// ホスト側で MLMC のパイロット実行 → 最適割当 → 本番推定までを行う。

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

constexpr float kAlbedo = 0.9f;
constexpr float kEnv = 1.0f;

struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 make_vec3(float x, float y, float z) {
    return Vec3{x, y, z};
}

__device__ __forceinline__ float dot3(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ Vec3 normalize3(Vec3 v) {
    float s = rsqrtf(dot3(v, v));
    return make_vec3(v.x * s, v.y * s, v.z * s);
}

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

// 内部点 x から方向 d へレイを飛ばす。
// 逃げた場合 (上面 z=+1 から出る) は true、壁に当たった場合は false で
// 交点と内向き法線を返す。
__device__ __forceinline__ bool trace_box(Vec3 x, Vec3 d, Vec3 &xh, Vec3 &n) {
    float tbest = 1e30f;
    Vec3 nbest = make_vec3(0.0f, 0.0f, 0.0f);
    const float o[3] = {x.x, x.y, x.z};
    const float dd[3] = {d.x, d.y, d.z};
    for (int axis = 0; axis < 3; ++axis) {
        for (int si = 0; si < 2; ++si) {
            float s = si == 0 ? -1.0f : 1.0f;
            if (axis == 2 && s > 0.0f) continue; // 上面は開いている
            if (dd[axis] == 0.0f) continue;
            float t = (s - o[axis]) / dd[axis];
            if (t > 1e-6f && t < tbest) {
                tbest = t;
                nbest = axis == 0 ? make_vec3(-s, 0.0f, 0.0f)
                        : axis == 1 ? make_vec3(0.0f, -s, 0.0f)
                                    : make_vec3(0.0f, 0.0f, -s);
            }
        }
    }
    if (d.z > 0.0f) {
        float ttop = (1.0f - x.z) / d.z;
        if (ttop < tbest) return true;
    }
    if (isinf(tbest)) return true;
    xh = make_vec3(x.x + tbest * d.x, x.y + tbest * d.y, x.z + tbest * d.z);
    n = nbest;
    return false;
}

__device__ __forceinline__ Vec3 cosine_hemisphere(unsigned int &s, Vec3 n) {
    Vec3 u = normalize3(make_vec3(normal(s), normal(s), normal(s)));
    return normalize3(make_vec3(n.x + u.x, n.y + u.y, n.z + u.z));
}

__global__ void delta_kernel(int level, int samples, double *sum, double *sumsq,
                             unsigned int seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= samples) return;
    unsigned int s = static_cast<unsigned int>(tid) * 2654435761u ^
                     static_cast<unsigned int>(level + 1) * 0x9E3779B9u ^ seed;
    if (s == 0u) s = 1u;

    Vec3 xh, n;
    if (trace_box(make_vec3(0.0f, 0.0f, 0.9f), make_vec3(0.0f, 0.0f, -1.0f), xh, n)) {
        double v = level == 0 ? static_cast<double>(kEnv) : 0.0;
        atomicAdd(sum, v);
        atomicAdd(sumsq, v * v);
        return;
    }
    float w = 1.0f;
    for (int b = 0; b <= level; ++b) {
        Vec3 d = cosine_hemisphere(s, n);
        w *= kAlbedo;
        bool esc = trace_box(xh, d, xh, n);
        if (b == level) {
            double v = esc ? static_cast<double>(w * kEnv) : 0.0;
            atomicAdd(sum, v);
            atomicAdd(sumsq, v * v);
            return;
        }
        if (esc) return;
    }
}

__global__ void plain_kernel(int level, int samples, double *sum, double *sumsq,
                             unsigned int seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= samples) return;
    unsigned int s = static_cast<unsigned int>(tid) * 2654435761u ^ 0x85EBCA6Bu ^ seed;
    if (s == 0u) s = 1u;

    Vec3 xh, n;
    if (trace_box(make_vec3(0.0f, 0.0f, 0.9f), make_vec3(0.0f, 0.0f, -1.0f), xh, n)) {
        atomicAdd(sum, static_cast<double>(kEnv));
        atomicAdd(sumsq, static_cast<double>(kEnv) * kEnv);
        return;
    }
    double acc = 0.0;
    float w = 1.0f;
    for (int b = 0; b <= level; ++b) {
        Vec3 d = cosine_hemisphere(s, n);
        w *= kAlbedo;
        bool esc = trace_box(xh, d, xh, n);
        if (esc) {
            acc += static_cast<double>(w * kEnv);
            break;
        }
    }
    atomicAdd(sum, acc);
    atomicAdd(sumsq, acc * acc);
}

using KernelFn = void (*)(int, int, double *, double *, unsigned int);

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
    const int L = 80;
    const int pilot = 2000;
    const double eps = 1e-3;

    std::printf("箱型パストレーサ MLMC (CUDA): albedo = %.1f, L = %d, ε = %.0e\n\n",
                kAlbedo, L, eps);

    std::vector<double> V(L + 1), C(L + 1), M(L + 1);
    for (int l = 0; l <= L; ++l) {
        double mean = 0.0;
        double var = 0.0;
        run_kernel(delta_kernel, l, pilot, 1234u + static_cast<unsigned int>(l), mean, var);
        V[l] = var;
        C[l] = static_cast<double>(l + 1);
    }

    double S = 0.0;
    for (int l = 0; l <= L; ++l) S += std::sqrt(V[l] * C[l]);

    double total_cost = 0.0;
    for (int l = 0; l <= L; ++l) {
        M[l] = std::ceil(2.0 / (eps * eps) * std::sqrt(V[l] / C[l]) * S);
        if (M[l] < 1.0) M[l] = 1.0;
        total_cost += M[l] * C[l];
    }

    std::printf("%3s %12s %8s %14s\n", "l", "V_l", "C_l", "M_l");
    for (int l = 0; l <= 10; ++l)
        std::printf("%3d %12.4e %8.0f %14.0f\n", l, V[l], C[l], M[l]);

    // V_l を書き出す (Julia 側で割当の照合に使う)
    FILE *vf = std::fopen("box_V.txt", "w");
    for (int l = 0; l <= L; ++l) std::fprintf(vf, "%.9g\n", V[l]);
    std::fclose(vf);

    double est = 0.0;
    double var_est = 0.0;
    for (int l = 0; l <= L; ++l) {
        double mean = 0.0;
        double var = 0.0;
        run_kernel(delta_kernel, l, static_cast<long long>(M[l]),
                   9876u + static_cast<unsigned int>(l), mean, var);
        est += mean;
        var_est += V[l] / M[l];
    }
    std::printf("\n総コスト = %.3e\n", total_cost);
    std::printf("MLMC 推定値 = %.6f, RMSE = %.2e\n", est, std::sqrt(var_est));

    const double plain_samples = total_cost / C[L];
    double pm = 0.0;
    double pv = 0.0;
    run_kernel(plain_kernel, L, pilot, 555u, pm, pv);
    std::printf("素朴な MC: サンプル数 = %.3e, 分散 = %.3e → RMSE = %.2e\n",
                plain_samples, pv, std::sqrt(pv / plain_samples));
    return 0;
}
