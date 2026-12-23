// HLSL の差分シェーダ (mlmc_toy.hlsl) を D3D12 で実行し CPU 参照と照合する
//
// ビルド (vcvars64 後): cl /EHsc /std:c++17 hlsl_toy.cpp d3d12.lib dxgi.lib
// 実行: mlmc_toy.cso がカレントにあること

#include <d3d12.h>
#include <dxgi1_6.h>
#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                          \
    do {                                                                     \
        HRESULT hr_ = (expr);                                                \
        if (FAILED(hr_)) {                                                   \
            std::fprintf(stderr, "FAILED %s (hr=0x%08lx) at %d\n", #expr,     \
                         (unsigned long)hr_, __LINE__);                       \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

struct Params {
    uint32_t level;
    uint32_t seed;
    uint32_t pad0;
    uint32_t pad1;
};

// シェーダと同じ xorshift / u01 / level_value
static uint32_t xorshift(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}
static float u01(uint32_t &s) {
    return (float)(xorshift(s) >> 8) / 16777216.0f;
}
static float level_value(float u, uint32_t level) {
    uint32_t n = 1u << level;
    uint32_t i = (u * n < (float)n) ? (uint32_t)(u * n) : n - 1u;
    float x = ((float)i + 0.5f) / (float)n;
    return 1.0f + x * x;
}

int main() {
    FILE *f = std::fopen("mlmc_toy.cso", "rb");
    if (!f) {
        std::fprintf(stderr, "mlmc_toy.cso がない\n");
        return EXIT_FAILURE;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<char> blob(sz);
    std::fread(blob.data(), 1, sz, f);
    std::fclose(f);

    const UINT nthreads = 64;
    const uint32_t level = 4;
    const uint32_t seed = 12345;

    IDXGIFactory6 *factory = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    ID3D12Device *dev = nullptr;
    CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    CHECK(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                             IID_PPV_ARGS(&adapter)));
    CHECK(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    adapter->Release();
    factory->Release();

    ID3D12CommandQueue *queue = nullptr;
    ID3D12CommandAllocator *alloc = nullptr;
    ID3D12GraphicsCommandList *list = nullptr;
    ID3D12Fence *fence = nullptr;
    HANDLE ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    UINT64 fv = 0;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    CHECK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
    CHECK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                     IID_PPV_ARGS(&alloc)));
    CHECK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc, nullptr,
                                 IID_PPV_ARGS(&list)));
    CHECK(list->Close());
    CHECK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));

    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    rp[0].Descriptor = {0, 0};
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[1].Descriptor = {0, 0};
    rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 2;
    rsd.pParameters = rp;
    ID3DBlob *rs = nullptr;
    CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs, nullptr));
    ID3D12RootSignature *root = nullptr;
    CHECK(dev->CreateRootSignature(0, rs->GetBufferPointer(), rs->GetBufferSize(),
                                   IID_PPV_ARGS(&root)));
    rs->Release();

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = root;
    pd.CS = {blob.data(), blob.size()};
    ID3D12PipelineState *pso = nullptr;
    CHECK(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)));

    auto make_buffer = [&](UINT64 bytes, D3D12_HEAP_TYPE heap,
                           D3D12_RESOURCE_FLAGS flags, ID3D12Resource **out) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = heap;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                           D3D12_RESOURCE_STATE_COMMON, nullptr,
                                           IID_PPV_ARGS(out)));
    };

    ID3D12Resource *cbuf = nullptr, *bout = nullptr, *bread = nullptr;
    make_buffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, &cbuf);
    make_buffer(sizeof(float) * nthreads, D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &bout);
    make_buffer(sizeof(float) * nthreads, D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_FLAG_NONE, &bread);

    void *p = nullptr;
    CHECK(cbuf->Map(0, nullptr, &p));
    Params prm{level, seed, 0, 0};
    std::memcpy(p, &prm, sizeof(prm));
    cbuf->Unmap(0, nullptr);

    CHECK(alloc->Reset());
    CHECK(list->Reset(alloc, nullptr));
    list->SetComputeRootSignature(root);
    list->SetPipelineState(pso);
    list->SetComputeRootConstantBufferView(0, cbuf->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(1, bout->GetGPUVirtualAddress());
    D3D12_RESOURCE_BARRIER bar = {};
    bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bar.Transition.pResource = bout;
    bar.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    bar.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list->ResourceBarrier(1, &bar);
    list->Dispatch(1, 1, 1);
    bar.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    list->ResourceBarrier(1, &bar);
    list->CopyResource(bread, bout);
    CHECK(list->Close());
    ID3D12CommandList *lists[] = {list};
    queue->ExecuteCommandLists(1, lists);
    CHECK(queue->Signal(fence, ++fv));
    CHECK(fence->SetEventOnCompletion(fv, ev));
    WaitForSingleObject(ev, INFINITE);

    float *pm = nullptr;
    CHECK(bread->Map(0, nullptr, (void **)&pm));
    double maxerr = 0.0;
    for (UINT t = 0; t < nthreads; ++t) {
        uint32_t s = seed ^ (t * 2654435761u) ^ 0x9E3779B9u;
        if (s == 0) s = 1;
        float u = u01(s);
        float pl = level_value(u, level);
        float pmm = level > 0 ? level_value(u, level - 1) : 0.0f;
        maxerr = std::fmax(maxerr, std::fabs(pm[t] - (pl - pmm)));
    }
    std::printf("差分シェーダ: スレッド %u, レベル %u, 最大絶対誤差 = %.3e\n", nthreads,
                level, maxerr);
    return maxerr < 1e-5 ? 0 : 1;
}
