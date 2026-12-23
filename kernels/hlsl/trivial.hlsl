RWStructuredBuffer<float> gOut : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    gOut[0] = 1.0;
}
