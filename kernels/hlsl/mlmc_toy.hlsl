// MLMC の 1D トイ問題 - HLSL コンピュートシェーダ
//
// f(x) = 1 + x^2,  I = ∫₀¹ f(x) dx = 4/3
// レベル l: [0,1] を 2^l 区間に分割した中点近似 P_l(u)
// 差分: Δ_l = P_l(u) - P_{l-1}(u)   (同じ u を共有 = カップリング)
//
// 1 スレッド = 1 サンプル。結果はスレッドごとに gOut へ書き出し、
// 集計 (平均・分散) はホスト側で行う。

cbuffer Params : register(b0)
{
    uint gLevel;
    uint gSeed;
    uint gPad0;
    uint gPad1;
};

RWStructuredBuffer<float> gOut : register(u0);

uint xorshift(inout uint s)
{
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float u01(inout uint s)
{
    return float(xorshift(s) >> 8) / 16777216.0;
}

float level_value(float u, uint level)
{
    uint n = 1u << level;
    uint i = min(uint(u * n), n - 1u);
    float x = (float(i) + 0.5) / float(n);
    return 1.0 + x * x;
}

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint s = gSeed ^ (id.x * 2654435761u) ^ 0x9E3779B9u;
    if (s == 0u) s = 1u;

    float u = u01(s);
    float pl = level_value(u, gLevel);
    float pm = gLevel > 0u ? level_value(u, gLevel - 1u) : 0.0;
    gOut[id.x] = pl - pm;
}
