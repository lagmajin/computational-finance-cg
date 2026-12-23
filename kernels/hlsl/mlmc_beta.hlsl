// 履歴混合の β 推定 - HLSL コンピュートシェーダ
//
// K, H の窓 (T サンプル) から (vK, vH, c, b) と
// β = clamp((vK-c)/(vK+vH-2c+b²), 0, 1) (分母 ≈ 0 は 0.5) を計算する。
// 1 スレッド = 1 画素。CUDA 版 (moment_tracker.cu) と同じ定義。

StructuredBuffer<float> gK : register(t0);
StructuredBuffer<float> gH : register(t1);
RWStructuredBuffer<float> gVK : register(u0);
RWStructuredBuffer<float> gVH : register(u1);
RWStructuredBuffer<float> gC : register(u2);
RWStructuredBuffer<float> gB : register(u3);
RWStructuredBuffer<float> gBeta : register(u4);
RWStructuredBuffer<float> gBetaD : register(u5);

cbuffer Params : register(b0)
{
    uint gT;
    uint gPixels;
    uint gPad0;
    uint gPad1;
};

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint p = id.x;
    if (p >= gPixels)
        return;

    double sK = 0;
    double sK2 = 0;
    double sH = 0;
    double sH2 = 0;
    double sKH = 0;
    double sKD = 0;
    double sD2 = 0;
    for (uint j = 0; j < gT; ++j)
    {
        double k = gK[p * gT + j];
        double h = gH[p * gT + j];
        double d = k - h;
        sK += k;
        sK2 += k * k;
        sH += h;
        sH2 += h * h;
        sKH += k * h;
        sKD += k * d;
        sD2 += d * d;
    }
    double T = (double)gT;
    double mK = sK / T;
    double mH = sH / T;
    double vK = (sK2 - T * mK * mK) / (T - 1.0);
    double vH = (sH2 - T * mH * mH) / (T - 1.0);
    double c = (sKH - T * mK * mH) / (T - 1.0);
    double b = mH - mK;
    gVK[p] = (float)vK;
    gVH[p] = (float)vH;
    gC[p] = (float)c;
    gB[p] = (float)b;
    double den = vK + vH - 2.0 * c + b * b;
    gBeta[p] = (float)(den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5);
    gBetaD[p] = (float)(sD2 > 1e-30 ? clamp(sKD / sD2, 0.0, 1.0) : 0.5);
}
