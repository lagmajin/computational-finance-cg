// MomentTracker の CUDA 版: 1 スレッド = 1 画素の窓 (T サンプル)
//
// MomentTracker (Julia, src/path_tracer.jl) と同じ (vK, vH, c, b) を計算し、
// ホスト側の参照実装と相互検証する。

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

__global__ void moment_kernel(const float *K, const float *H, int T, int npix,
                              float *vK, float *vH, float *c, float *b,
                              float *beta, float *betaD) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npix) return;
    const float *kp = K + (long long)p * T;
    const float *hp = H + (long long)p * T;
    double sK = 0, sK2 = 0, sH = 0, sH2 = 0, sKH = 0, sKD = 0, sD2 = 0;
    for (int j = 0; j < T; ++j) {
        double k = kp[j];
        double h = hp[j];
        double d = k - h;
        sK += k;
        sK2 += k * k;
        sH += h;
        sH2 += h * h;
        sKH += k * h;
        sKD += k * d;
        sD2 += d * d;
    }
    double mK = sK / T;
    double mH = sH / T;
    double rvK = (sK2 - T * mK * mK) / (T - 1);
    double rvH = (sH2 - T * mH * mH) / (T - 1);
    double rc = (sKH - T * mK * mH) / (T - 1);
    double rb = mH - mK;
    vK[p] = (float)rvK;
    vH[p] = (float)rvH;
    c[p] = (float)rc;
    b[p] = (float)rb;
    double den = rvK + rvH - 2 * rc + rb * rb;
    beta[p] = (float)(den > 1e-12 ? fmin(fmax((rvK - rc) / den, 0.0), 1.0) : 0.5);
    betaD[p] = (float)(sD2 > 1e-30 ? fmin(fmax(sKD / sD2, 0.0), 1.0) : 0.5);
}

// 決定的な LCG (ホスト)
static unsigned long long lcg_state = 42;
static double lcg_uniform() {
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((lcg_state >> 11) & ((1ULL << 53) - 1)) / (double)(1ULL << 53);
}

int main() {
    const int npix = 1024;
    const int T = 256;
    std::vector<float> K(npix * T), H(npix * T);
    for (int i = 0; i < npix * T; ++i) {
        double u = lcg_uniform();
        double v = lcg_uniform();
        K[i] = (float)((u < 0.9 ? 0.0 : 2.0) * v); // スパイク状
        H[i] = (float)(0.5 * K[i] + 0.1 * (lcg_uniform() - 0.5));
    }

    float *dK = nullptr, *dH = nullptr, *dvK = nullptr, *dvH = nullptr, *dc = nullptr,
          *db = nullptr, *dbeta = nullptr, *dbetaD = nullptr;
    CUDA_CHECK(cudaMalloc(&dK, sizeof(float) * npix * T));
    CUDA_CHECK(cudaMalloc(&dH, sizeof(float) * npix * T));
    CUDA_CHECK(cudaMalloc(&dvK, sizeof(float) * npix));
    CUDA_CHECK(cudaMalloc(&dvH, sizeof(float) * npix));
    CUDA_CHECK(cudaMalloc(&dc, sizeof(float) * npix));
    CUDA_CHECK(cudaMalloc(&db, sizeof(float) * npix));
    CUDA_CHECK(cudaMalloc(&dbeta, sizeof(float) * npix));
    CUDA_CHECK(cudaMalloc(&dbetaD, sizeof(float) * npix));
    CUDA_CHECK(cudaMemcpy(dK, K.data(), sizeof(float) * npix * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dH, H.data(), sizeof(float) * npix * T, cudaMemcpyHostToDevice));

    moment_kernel<<<(npix + 255) / 256, 256>>>(dK, dH, T, npix, dvK, dvH, dc, db, dbeta, dbetaD);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> vK(npix), vH(npix), c(npix), b(npix), beta(npix), betaD(npix);
    CUDA_CHECK(cudaMemcpy(vK.data(), dvK, sizeof(float) * npix, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(vH.data(), dvH, sizeof(float) * npix, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(c.data(), dc, sizeof(float) * npix, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), db, sizeof(float) * npix, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(beta.data(), dbeta, sizeof(float) * npix, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(betaD.data(), dbetaD, sizeof(float) * npix, cudaMemcpyDeviceToHost));

    // ホスト参照
    double maxerr = 0.0;
    for (int p = 0; p < npix; ++p) {
        double sK = 0, sK2 = 0, sH = 0, sH2 = 0, sKH = 0, sKD = 0, sD2 = 0;
        for (int j = 0; j < T; ++j) {
            double k = K[p * T + j];
            double h = H[p * T + j];
            sK += k;
            sK2 += k * k;
            sH += h;
            sH2 += h * h;
            sKH += k * h;
        sKD += k * (k - h);
        sD2 += (k - h) * (k - h);
        }
        double mK = sK / T, mH = sH / T;
        double rvK = (sK2 - T * mK * mK) / (T - 1);
        double rvH = (sH2 - T * mH * mH) / (T - 1);
        double rc = (sKH - T * mK * mH) / (T - 1);
        double rb = mH - mK;
        maxerr = std::fmax(maxerr, std::fabs(vK[p] - rvK));
        maxerr = std::fmax(maxerr, std::fabs(vH[p] - rvH));
        maxerr = std::fmax(maxerr, std::fabs(c[p] - rc));
        maxerr = std::fmax(maxerr, std::fabs(b[p] - rb));
        double rden = rvK + rvH - 2 * rc + rb * rb;
        double rbeta = rden > 1e-12 ? std::fmin(std::fmax((rvK - rc) / rden, 0.0), 1.0)
                                    : 0.5;
        maxerr = std::fmax(maxerr, std::fabs(beta[p] - rbeta));
        double rbetaD = sD2 > 1e-30 ? std::fmin(std::fmax(sKD / sD2, 0.0), 1.0) : 0.5;
        maxerr = std::fmax(maxerr, std::fabs(betaD[p] - rbetaD));
    }
    std::printf("画素数 %d, 窓 %d, 最大絶対誤差 (β 含む) = %.3e\n", npix, T, maxerr);

    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dH));
    CUDA_CHECK(cudaFree(dvK));
    CUDA_CHECK(cudaFree(dvH));
    CUDA_CHECK(cudaFree(dc));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dbeta));
    CUDA_CHECK(cudaFree(dbetaD));
    return maxerr < 1e-4 ? 0 : 1;
}
