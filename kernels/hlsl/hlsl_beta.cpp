// HLSL の β 推定シェーダ (mlmc_beta.hlsl) を D3D12 で実行し CPU 参照と照合する
//
// ビルド (vcvars64 後): cl /EHsc /std:c++17 hlsl_beta.cpp d3d12.lib dxgi.lib
// 実行: mlmc_beta.cso がカレントにあること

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
    uint32_t T;
    uint32_t pixels;
    uint32_t pad0;
    uint32_t pad1;
};

int main() {
    FILE *f = std::fopen("mlmc_beta.cso", "rb");
    if (!f) {
        std::fprintf(stderr, "mlmc_beta.cso がない\n");
        return EXIT_FAILURE;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<char> blob(sz);
    std::fread(blob.data(), 1, sz, f);
    std::fclose(f);

    const UINT T = 256;
    const UINT npix = 512;
    std::vector<float> K(npix * T), H(npix * T);
    for (UINT i = 0; i < npix * T; ++i) {
        float u = (float)((i * 2654435761u) % 1000) / 1000.0f;
        float v = (float)((i * 40503u) % 1000) / 1000.0f;
        K[i] = (u < 0.9f ? 0.0f : 2.0f) * v;
        H[i] = 0.5f * K[i] + 0.1f * (v - 0.5f);
    }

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

    // ルートシグネチャ: CBV b0, SRV t0, t1, UAV u0..u4
    D3D12_ROOT_PARAMETER rp[9] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    rp[0].Descriptor = {0, 0};
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    for (int i = 1; i <= 8; ++i) {
        rp[i].ParameterType = (i <= 2) ? D3D12_ROOT_PARAMETER_TYPE_SRV
                                      : D3D12_ROOT_PARAMETER_TYPE_UAV;
        rp[i].Descriptor = {(UINT)(i <= 2 ? i - 1 : i - 3), 0};
        rp[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 9;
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

    ID3D12Resource *bK = nullptr, *bH = nullptr, *cbuf = nullptr;
    make_buffer(sizeof(float) * npix * T, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, &bK);
    make_buffer(sizeof(float) * npix * T, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, &bH);
    make_buffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, &cbuf);

    const char *names[6] = {"vK", "vH", "c", "b", "beta", "betaD"};
    ID3D12Resource *outs[6] = {};
    ID3D12Resource *reads[6] = {};
    for (int i = 0; i < 6; ++i) {
        make_buffer(sizeof(float) * npix, D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &outs[i]);
        make_buffer(sizeof(float) * npix, D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_FLAG_NONE, &reads[i]);
    }

    auto write = [&](ID3D12Resource *res, const void *src, UINT64 bytes) {
        void *p = nullptr;
        CHECK(res->Map(0, nullptr, &p));
        std::memcpy(p, src, bytes);
        res->Unmap(0, nullptr);
    };
    write(bK, K.data(), sizeof(float) * npix * T);
    write(bH, H.data(), sizeof(float) * npix * T);
    Params prm{T, npix, 0, 0};
    write(cbuf, &prm, sizeof(prm));

    CHECK(alloc->Reset());
    CHECK(list->Reset(alloc, nullptr));
    list->SetComputeRootSignature(root);
    list->SetPipelineState(pso);
    list->SetComputeRootConstantBufferView(0, cbuf->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(1, bK->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(2, bH->GetGPUVirtualAddress());
    for (int i = 0; i < 6; ++i)
        list->SetComputeRootUnorderedAccessView(3 + i, outs[i]->GetGPUVirtualAddress());

    D3D12_RESOURCE_BARRIER bar[6] = {};
    for (int i = 0; i < 6; ++i) {
        bar[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bar[i].Transition.pResource = outs[i];
        bar[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        bar[i].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        bar[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    }
    list->ResourceBarrier(6, bar);
    list->Dispatch((npix + 63) / 64, 1, 1);
    D3D12_RESOURCE_BARRIER outbar[6] = {};
    for (int i = 0; i < 6; ++i) {
        outbar[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        outbar[i].Transition.pResource = outs[i];
        outbar[i].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        outbar[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        outbar[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    }
    list->ResourceBarrier(6, outbar);
    for (int i = 0; i < 6; ++i) list->CopyResource(reads[i], outs[i]);
    CHECK(list->Close());
    ID3D12CommandList *lists[] = {list};
    queue->ExecuteCommandLists(1, lists);
    CHECK(queue->Signal(fence, ++fv));
    CHECK(fence->SetEventOnCompletion(fv, ev));
    WaitForSingleObject(ev, INFINITE);

    // CPU 参照と照合
    double maxerr = 0.0;
    double errs[6] = {};
    for (int i = 0; i < 6; ++i) {
        float *pm = nullptr;
        CHECK(reads[i]->Map(0, nullptr, (void **)&pm));
        for (UINT p = 0; p < npix; ++p) {
            double sK = 0, sK2 = 0, sH = 0, sH2 = 0, sKH = 0, sKD = 0, sD2 = 0;
            for (UINT j = 0; j < T; ++j) {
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
            double den = rvK + rvH - 2 * rc + rb * rb;
            double rbeta = den > 1e-12 ? std::fmin(std::fmax((rvK - rc) / den, 0.0), 1.0) : 0.5;
            double rbetaD = sD2 > 1e-30 ? std::fmin(std::fmax(sKD / sD2, 0.0), 1.0) : 0.5;
            double ref = i == 0 ? rvK : i == 1 ? rvH : i == 2 ? rc : i == 3 ? rb : i == 4 ? rbeta : rbetaD;
            errs[i] = std::fmax(errs[i], std::fabs(pm[p] - ref));
            maxerr = std::fmax(maxerr, std::fabs(pm[p] - ref));
        }
        reads[i]->Unmap(0, nullptr);
    }
    for (int i = 0; i < 6; ++i) std::printf("  %s: 最大誤差 %.3e\n", names[i], errs[i]);
    std::printf("β 推定シェーダ: 画素 %u, 窓 %u, 最大絶対誤差 = %.3e\n", npix, T, maxerr);
    return maxerr < 1e-4 ? 0 : 1;
}
