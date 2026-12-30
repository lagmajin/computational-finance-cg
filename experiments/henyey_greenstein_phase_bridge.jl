# julia --startup-file=no experiments/henyey_greenstein_phase_bridge.jl
# FE->CG 橋渡し (体積散乱・位相関数): Henyey-Greenstein 異方性 phase の逆 CDF サンプリング。
#
# 体積レンダリングで自由飛行・消滅 (Beer-Lambert/Woodcock: 距離・密度) と対になる「角度散乱」。
# HG phase は cosθ=μ の周辺密度 p(μ)=(1-g^2)/(2(1+g^2-2g μ)^{3/2}), μ∈[-1,1], 平均 cosθ=g。
# 逆 CDF (PBRT sampleHG): u~U[0,1];  g≈0 は等方 μ=1-2u;  それ以外は
#   s = (1-g^2)/(1-g+2g u);   μ = (1+g^2 - s^2)/(2g)
# u=0 で -1, u=1 で +1 を取り μ∈[-1,1] を満たす。完全 3D 方向は φ=2πV を別に付けるが、
# 平均 cosθ の検証には μ の周辺サンプルだけで十分。
#
# FE/MC 対応: 逆変換 RN・位相 pdf の正規化と IS 提案 (free-flight collision の T/p=1/σ 相殺、
# cosine_hemisphere_is の f/p=π 完全 IS と同じ尤度比/密度の骨格)。g は異方性・平均 cosine パラメータ。
# exponential_race / memoryless_survival_hazard / volume_freeflight (空間・距離) に角度散乱を加える
# 体積パストレーシング部品。QMC/stratified/antithetic で u を相関化すると分散が下がる。
# 注意: 単一 HG ローブ・スカラー Float 検証。複数ローブ/スペクトル・Smith/GGX 表面 BSDF・
# 実クラウド/煙トレーサ・MIS/MLT は別。Julia 1.13.5 フルパス --startup-file=no。
using Test, Printf, Random

# HG 逆 CDF: 一様乱数 u と異方性 g から散乱角 cosθ=μ を返す。
function hg_sample_mu(u, g)
    if abs(g) < 1e-3
        return 1 - 2*u                      # 等方 g=0: μ~U[-1,1]
    end
    s = (1 - g*g)/(1 - g + 2*g*u)
    return (1 + g*g - s*s)/(2*g)
end

@testset "HG phase: inverse-CDF deterministic checks" begin
    g = 0.5
    # u=1/2: 1-g+2gu = 0.5+0.5=1.0; s=0.75; s^2=0.5625; μ=(1.25-0.5625)/1.0=0.6875。
    @test isapprox(hg_sample_mu(0.5, g), 0.6875; atol=1e-12)
    # 端点 u=0 -> -1, u=1 -> +1 (g>0)。
    @test isapprox(hg_sample_mu(0.0, g), -1.0; atol=1e-12)
    @test isapprox(hg_sample_mu(1.0, g),  1.0; atol=1e-12)
    # 等方 g=0 は μ=1-2u。
    @test isapprox(hg_sample_mu(0.25, 0.0),  0.5; atol=1e-12)
    @test isapprox(hg_sample_mu(0.75, 0.0), -0.5; atol=1e-12)
end

@testset "HG phase: seeded MC mean cosine converges to anisotropy g" begin
    rng = MersenneTwister(20261235)
    N = 300_000
    g = 0.5
    s = 0.0
    for _ in 1:N
        s += hg_sample_mu(rand(rng), g)
    end
    m = s/N
    @test abs(m - g) < 0.01     # μ∈[-1,1], 大 N で SE は十分小さい

    @printf("HG phase bridge: g=%.2f inverse-CDF mu(u); deterministic u=.5 -> %.4f, endpoints -1/+1; MC N=%d mean cos=%.4f (exact g=%.2f); isotropic g=0 -> uniform mu=1-2u\n",
            g, hg_sample_mu(0.5, g), N, m, g)
end
