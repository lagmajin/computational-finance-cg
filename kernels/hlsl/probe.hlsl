// ルートシグネチャ二分探索用のプローブ (e0..e4 で使うリソースを増やす)
RWStructuredBuffer<float> u0buf : register(u0);
RWStructuredBuffer<float> u1buf : register(u1);
StructuredBuffer<float> t0buf : register(t0);
StructuredBuffer<float> t1buf : register(t1);
cbuffer Params : register(b0)
{
    uint gN;
};

[numthreads(1, 1, 1)]
void e0(uint3 id : SV_DispatchThreadID) { u0buf[0] = 1.0; }

[numthreads(1, 1, 1)]
void e1(uint3 id : SV_DispatchThreadID) { u0buf[0] = t0buf[0]; }

[numthreads(1, 1, 1)]
void e2(uint3 id : SV_DispatchThreadID) { u0buf[0] = t0buf[0] + t1buf[0]; }

[numthreads(1, 1, 1)]
void e3(uint3 id : SV_DispatchThreadID) { u0buf[0] = t0buf[0] + t1buf[0] + gN; }

[numthreads(1, 1, 1)]
void e4(uint3 id : SV_DispatchThreadID)
{
    u0buf[0] = t0buf[0] + t1buf[0] + gN;
    u1buf[0] = 2.0;
}
