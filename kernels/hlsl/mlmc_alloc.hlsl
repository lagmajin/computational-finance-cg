// MLMC のサンプル割当 - HLSL コンピュートシェーダ
//
// 入力: V (分散), C (コスト) を n 個
//   S = Σ √(V_i C_i),  M_i = max(1, ⌈2 ε⁻² √(V_i/C_i) S⌉),  cost = Σ M_i C_i
// 1 グループ (64 スレッド) で全インデックスを処理する。CUDA 版 (mlmc_alloc.cu) と
// 同じ定義。

StructuredBuffer<float> gV : register(t0);
StructuredBuffer<float> gC : register(t1);
RWStructuredBuffer<float> gM : register(u0);
RWStructuredBuffer<float> gCost : register(u1);

cbuffer Params : register(b0)
{
    uint gN;
    float gEps;
    uint gPad0;
    uint gPad1;
};

groupshared float sRed[64];

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint tid = id.x;

    float local = 0.0;
    for (uint i = tid; i < gN; i += 64)
        local += sqrt(gV[i] * gC[i]);
    sRed[tid] = local;
    GroupMemoryBarrierWithGroupSync();
    for (uint s1 = 32; s1 > 0; s1 >>= 1)
    {
        if (tid < s1)
            sRed[tid] += sRed[tid + s1];
        GroupMemoryBarrierWithGroupSync();
    }
    float S = sRed[0];

    float cost = 0.0;
    for (uint j = tid; j < gN; j += 64)
    {
        float m = max(1.0, ceil(2.0 / (gEps * gEps) * sqrt(gV[j] / gC[j]) * S));
        gM[j] = m;
        cost += m * gC[j];
    }
    sRed[tid] = cost;
    GroupMemoryBarrierWithGroupSync();
    for (uint s2 = 32; s2 > 0; s2 >>= 1)
    {
        if (tid < s2)
            sRed[tid] += sRed[tid + s2];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0)
        gCost[0] = sRed[0];
}
