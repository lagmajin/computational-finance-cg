// HLSL の割当シェーダを D3D12 で実行し、CPU 参照値と照合する最小ホスト
//
// 前提: mlmc_alloc.cso (dxc でコンパイル済み) がカレントディレクトリにある。
// ビルド例 (vcvars64 読み込み後):
//   cl /EHsc /std:c++17 hlsl_exec.cpp d3d12.lib dxgi.lib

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
            std::fprintf(stderr, "FAILED %s (hr=0x%08lx) at %s:%d\n", #expr,  \
                         (unsigned long)hr_, __FILE__, __LINE__);            \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

struct Params {
    uint32_t n;
    float eps;
    uint32_t pad0;
    uint32_t pad1;
};

static ID3D12Device *g_device = nullptr;
static ID3D12CommandQueue *g_queue = nullptr;
static ID3D12CommandAllocator *g_alloc = nullptr;
static ID3D12GraphicsCommandList *g_list = nullptr;
static ID3D12Fence *g_fence = nullptr;
static HANDLE g_event = nullptr;
static UINT64 g_fence_value = 0;

static void wait_gpu() {
    CHECK(g_queue->Signal(g_fence, ++g_fence_value));
    CHECK(g_fence->SetEventOnCompletion(g_fence_value, g_event));
    WaitForSingleObject(g_event, INFINITE);
}

int main() {
    // シェーダ読み込み
    FILE *f = std::fopen("mlmc_alloc.cso", "rb");
    if (!f) {
        std::fprintf(stderr, "mlmc_alloc.cso がない\n");
        return EXIT_FAILURE;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<char> blob(sz);
    std::fread(blob.data(), 1, sz, f);
    std::fclose(f);

    // 入出力データ
    const UINT n = 246;
    const float eps = 2e-2f;
    std::vector<float> V(n), C(n);
    for (UINT i = 0; i < n; ++i) {
        V[i] = 0.15f * std::pow(0.8f, (float)(i % 41)) * std::pow(0.25f, (float)(i / 41)) + 1e-8f;
        C[i] = (float)((i % 41 + 1) * (1 << (i / 41)));
    }

    // デバイス
    IDXGIFactory6 *factory = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    CHECK(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                             IID_PPV_ARGS(&adapter)));
    {
        DXGI_ADAPTER_DESC1 ad = {};
        adapter->GetDesc1(&ad);
        std::printf("adapter: %ls (VRAM %llu MB)\n", ad.Description,
                    (unsigned long long)(ad.DedicatedVideoMemory >> 20));
    }
    CHECK(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g_device)));
    adapter->Release();
    factory->Release();

    D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_0};
    g_device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
    std::printf("max shader model = 0x%x, cso size = %ld\n", sm.HighestShaderModel, sz);

    // 自明シェーダ (trivial.cso) があれば PSO の疎通を確認
    {
        FILE *tf = std::fopen("trivial.cso", "rb");
        if (tf) {
            std::fseek(tf, 0, SEEK_END);
            long tsz = std::ftell(tf);
            std::fseek(tf, 0, SEEK_SET);
            std::vector<char> tb(tsz);
            std::fread(tb.data(), 1, tsz, tf);
            std::fclose(tf);
            // UAV 1 個のルートシグネチャ
            D3D12_ROOT_PARAMETER trp = {};
            trp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            trp.Descriptor = {0, 0};
            trp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC trsd = {};
            trsd.NumParameters = 1;
            trsd.pParameters = &trp;
            ID3DBlob *trs = nullptr;
            ID3DBlob *tre = nullptr;
            HRESULT hr1 = D3D12SerializeRootSignature(
                &trsd, D3D_ROOT_SIGNATURE_VERSION_1, &trs, &tre);
            ID3D12RootSignature *troot = nullptr;
            if (SUCCEEDED(hr1)) {
                g_device->CreateRootSignature(0, trs->GetBufferPointer(),
                                              trs->GetBufferSize(),
                                              IID_PPV_ARGS(&troot));
            } else if (tre) {
                std::printf("自明 RS の直列化エラー: %s\n", (char *)tre->GetBufferPointer());
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC td = {};
            td.pRootSignature = troot;
            td.CS = {tb.data(), (SIZE_T)tsz};
            ID3D12PipelineState *tp = nullptr;
            HRESULT thr = g_device->CreateComputePipelineState(&td, IID_PPV_ARGS(&tp));
            std::printf("自明シェーダの PSO: %s (hr=0x%08lx)\n",
                        SUCCEEDED(thr) ? "成功" : "失敗", (unsigned long)thr);
            if (tp) tp->Release();
            if (troot) troot->Release();
            if (trs) trs->Release();
        }
    }

    D3D12_COMMAND_QUEUE_DESC qdesc = {};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    CHECK(g_device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&g_queue)));
    CHECK(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                          IID_PPV_ARGS(&g_alloc)));
    CHECK(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, g_alloc,
                                     nullptr, IID_PPV_ARGS(&g_list)));
    CHECK(g_list->Close());
    CHECK(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_fence)));
    g_event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!g_event) return EXIT_FAILURE;

    // ルートシグネチャ (b0 CBV, t0/t1 SRV, u0/u1 UAV)
    D3D12_ROOT_PARAMETER rp[5] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    rp[0].Descriptor = {0, 0};
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rp[1].Descriptor = {0, 0}; // t0
    rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rp[2].Descriptor = {1, 0}; // t1
    rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[3].Descriptor = {0, 0}; // u0
    rp[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[4].Descriptor = {1, 0}; // u1
    rp[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 5;
    rsd.pParameters = rp;
    ID3DBlob *rs_blob = nullptr;
    ID3DBlob *rs_err = nullptr;
    CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob,
                                      &rs_err));
    ID3D12RootSignature *root_sig = nullptr;
    CHECK(g_device->CreateRootSignature(0, rs_blob->GetBufferPointer(),
                                        rs_blob->GetBufferSize(),
                                        IID_PPV_ARGS(&root_sig)));
    rs_blob->Release();

    // PSO
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
    pso_desc.pRootSignature = root_sig;
    pso_desc.CS = {blob.data(), (SIZE_T)sz};
    ID3D12PipelineState *pso = nullptr;
    CHECK(g_device->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&pso)));

    // バッファ確保ヘルパ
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
        CHECK(g_device->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
            nullptr, IID_PPV_ARGS(out)));
    };

    ID3D12Resource *bv = nullptr, *bc = nullptr, *bm = nullptr, *bcost = nullptr;
    ID3D12Resource *rm = nullptr, *rcost = nullptr, *cb = nullptr;
    make_buffer(sizeof(float) * n, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, &bv);
    make_buffer(sizeof(float) * n, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, &bc);
    make_buffer(sizeof(float) * n, D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &bm);
    make_buffer(sizeof(float), D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &bcost);
    make_buffer(sizeof(float) * n, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, &rm);
    make_buffer(sizeof(float), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, &rcost);
    make_buffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, &cb);

    // 書き込み
    auto write = [&](ID3D12Resource *res, const void *src, UINT64 bytes) {
        void *p = nullptr;
        CHECK(res->Map(0, nullptr, &p));
        std::memcpy(p, src, bytes);
        res->Unmap(0, nullptr);
    };
    write(bv, V.data(), sizeof(float) * n);
    write(bc, C.data(), sizeof(float) * n);
    Params prm{n, eps, 0, 0};
    write(cb, &prm, sizeof(prm));

    // UAV 状態へ遷移
    D3D12_RESOURCE_BARRIER barriers[2] = {};
    for (int i = 0; i < 2; ++i) {
        barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barriers[i].Transition.pResource = i == 0 ? bm : bcost;
        barriers[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        barriers[i].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barriers[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    }

    CHECK(g_alloc->Reset());
    CHECK(g_list->Reset(g_alloc, nullptr));
    g_list->SetComputeRootSignature(root_sig);
    g_list->SetPipelineState(pso);
    g_list->SetComputeRootConstantBufferView(0, cb->GetGPUVirtualAddress());
    g_list->SetComputeRootShaderResourceView(1, bv->GetGPUVirtualAddress());
    g_list->SetComputeRootShaderResourceView(2, bc->GetGPUVirtualAddress());
    g_list->SetComputeRootUnorderedAccessView(3, bm->GetGPUVirtualAddress());
    g_list->SetComputeRootUnorderedAccessView(4, bcost->GetGPUVirtualAddress());
    g_list->ResourceBarrier(2, barriers);
    g_list->Dispatch(1, 1, 1);
    // 読み戻しへ遷移
    D3D12_RESOURCE_BARRIER out_bar[2] = {};
    for (int i = 0; i < 2; ++i) {
        out_bar[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        out_bar[i].Transition.pResource = i == 0 ? bm : bcost;
        out_bar[i].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        out_bar[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        out_bar[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    }
    g_list->ResourceBarrier(2, out_bar);
    g_list->CopyResource(rm, bm);
    g_list->CopyResource(rcost, bcost);
    CHECK(g_list->Close());
    ID3D12CommandList *lists[] = {g_list};
    g_queue->ExecuteCommandLists(1, lists);
    wait_gpu();

    // 読み戻して照合
    float *pm = nullptr, *pc = nullptr;
    CHECK(rm->Map(0, nullptr, (void **)&pm));
    CHECK(rcost->Map(0, nullptr, (void **)&pc));
    double S = 0.0;
    for (UINT i = 0; i < n; ++i) S += std::sqrt((double)V[i] * C[i]);
    double maxd = 0.0, costref = 0.0;
    for (UINT i = 0; i < n; ++i) {
        double mref = std::fmax(1.0, std::ceil(2.0 / (eps * eps) * std::sqrt(V[i] / C[i]) * S));
        maxd = std::fmax(maxd, std::fabs(pm[i] - mref));
        costref += mref * C[i];
    }
    std::printf("S = %.4f, 最大 |M - Mref| = %.3e, コスト GPU %.6e / 参照 %.6e\n", S,
                maxd, pc[0], costref);
    int code = (maxd < 0.5 && std::fabs(pc[0] - costref) / costref < 1e-4) ? 0 : 1;
    return code;
}
