// ルートシグネチャの二分探索: パラメータを 1 個ずつ増やして PSO 作成を試す
//
// ビルド (vcvars64 後): cl /EHsc /std:c++17 selftest.cpp d3d12.lib dxgi.lib
// 実行: cs_e0.cso .. cs_e4.cso がカレントにあること

#include <d3d12.h>
#include <dxgi1_6.h>
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr)                                                          \
    do {                                                                     \
        HRESULT hr_ = (expr);                                                \
        if (FAILED(hr_)) {                                                   \
            std::fprintf(stderr, "FAILED %s (hr=0x%08lx)\n", #expr,           \
                         (unsigned long)hr_);                                \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

static std::vector<char> load(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<char> b(sz);
    std::fread(b.data(), 1, sz, f);
    std::fclose(f);
    return b;
}

int main() {
    IDXGIFactory6 *factory = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    ID3D12Device *dev = nullptr;
    CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    CHECK(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                             IID_PPV_ARGS(&adapter)));
    CHECK(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    adapter->Release();
    factory->Release();

    // 追加順: UAV u0, SRV t0, SRV t1, CBV b0, UAV u1
    D3D12_ROOT_PARAMETER rp[5] = {};
    rp[0] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[0].Descriptor = {0, 0};
    rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1] = {};
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rp[1].Descriptor = {0, 0};
    rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[2] = {};
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rp[2].Descriptor = {1, 0};
    rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[3] = {};
    rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    rp[3].Descriptor = {0, 0};
    rp[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[4] = {};
    rp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rp[4].Descriptor = {1, 0};
    rp[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    for (int k = 1; k <= 5; ++k) {
        char path[64];
        std::snprintf(path, sizeof(path), "cs_e%d.cso", k - 1);
        auto blob = load(path);
        if (blob.empty()) {
            std::printf("k=%d: %s がない\n", k, path);
            continue;
        }
        D3D12_ROOT_SIGNATURE_DESC rsd = {};
        rsd.NumParameters = k;
        rsd.pParameters = rp;
        ID3DBlob *rs = nullptr;
        ID3DBlob *err = nullptr;
        CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs, &err));
        ID3D12RootSignature *root = nullptr;
        CHECK(dev->CreateRootSignature(0, rs->GetBufferPointer(), rs->GetBufferSize(),
                                       IID_PPV_ARGS(&root)));
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = root;
        pd.CS = {blob.data(), blob.size()};
        ID3D12PipelineState *pso = nullptr;
        HRESULT hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
        std::printf("パラメータ %d 個 (%s): %s (hr=0x%08lx)\n", k, path,
                    SUCCEEDED(hr) ? "成功" : "失敗", (unsigned long)hr);
        if (pso) pso->Release();
        root->Release();
        rs->Release();
    }
    dev->Release();
    return 0;
}
