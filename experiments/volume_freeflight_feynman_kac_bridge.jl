# julia --startup-file=no experiments/volume_freeflight_feynman_kac_bridge.jl
# FE->CG 橋渡し (連続/体積編): 自由飛行・Beer-Lambert・体積レンダリング積分と
# 連続割引/Feynman-Kac resolvent の対応。超越関数は Rational でなく Float64 解析基準
# (決定論的 isapprox, MC 乱数なし) で検証する reference core。
#
# CG 体積光輸送: 一様消滅係数 σ_t の媒体で透過率 T(x)=exp(-σ_t x) (Beer-Lambert)。
# 光源/内方散乱 Q=h が視線に沿って一様なら、無限距離の放射輝度は
#   L_inf = ∫_0^∞ h exp(-σ_t x) dx = h/σ_t  (連続 resolvent/永久債)。
# 有限レイ長 D: L(D)=h(1-exp(-σ_t D))/σ_t (連続 annuity)。
# 次の相互作用までの自由飛行距離 X~Exp(σ_t), P(X>x)=exp(-σ_t x), E[X]=1/σ_t,
# 無記憶 P(X>s+t|X>s)=P(X>t) (exponential_race / memoryless_survival_hazard)。
#
# FE 対応: exp(-σ_t x) はハザード/割引による連続生存・割引因子 (信用/死亡/連続金利)、
# ∫ h e^{-σx} dx = h/σ は Feynman-Kac の割引期待ペイオフ resolvent・連続永久債/annuity、
# 自由飛行という停止時刻は Wald/optional stopping。離散 albedo 幾何和 hΣρ^t
# (light_path_rr_bridge / annuity_perpetuity) の連続極限がこの体積積分で、
# 薄い層 Δ の τ=e^{-σΔ} 幾何和 hΔ(1-τ^N)/(1-τ) が Ray-march/層別体積レンダラに対応する。
using Test, Printf

transmittance(sigma, x) = exp(-sigma*x)
volume_radiance_finite(h, sigma, D) = h*(1 - exp(-sigma*D))/sigma
volume_radiance_infinite(h, sigma) = h/sigma
freeflight_survival(sigma, x) = exp(-sigma*x)

@testset "FE->CG bridge: Beer-Lambert free-flight integral = continuous discount resolvent" begin
    sigma, h = 2.0, 1.0

    # 無限媒体: L=h/σ=0.5 (連続永久債/resolvent)。
    @test isapprox(volume_radiance_infinite(h, sigma), 0.5; atol=1e-12)

    # 有限 D=1: (1-e^{-2})/2 ≈ 0.432332358。
    L1 = volume_radiance_finite(h, sigma, 1.0)
    @test isapprox(L1, (1-exp(-2.0))/2; atol=1e-12)
    @test isapprox(L1, 0.4323323583816934; atol=1e-10)
    @test L1 < volume_radiance_infinite(h, sigma)

    # 光学的に薄い (σD<<1): L≈hD (散乱/吸収がほぼ無い視線の線形応答)。
    Dthin = 1e-4
    @test isapprox(volume_radiance_finite(h, sigma, Dthin), h*Dthin; rtol=1e-3)

    # D 大で無限媒体値に収束。
    @test isapprox(volume_radiance_finite(h, sigma, 5.0), 0.5; atol=1e-4)

    # 自由飛行: 生存 P(X>x)=e^{-σx}, 平均 1/σ, 無記憶性。
    @test isapprox(freeflight_survival(sigma, 0.3), exp(-0.6); atol=1e-12)
    @test isapprox(1/sigma, 0.5; atol=1e-12)
    s, t = 0.3, 0.5
    cond = freeflight_survival(sigma, s+t)/freeflight_survival(sigma, s)  # P(X>s+t|X>s)
    @test isapprox(cond, freeflight_survival(sigma, t); atol=1e-12)       # =P(X>t)

    # 離散層 (Ray-march) の幾何和が連続体積積分に収束: Δ=0.005, D=1, τ=e^{-σΔ}。
    Δ = 0.005
    N = round(Int, 1.0/Δ)
    τ = exp(-sigma*Δ)
    L_layer = (h*Δ)*(1 - τ^N)/(1 - τ)     # 各層の光源 hΔ が τ^i で減衰 (annuity 幾何和)
    @test isapprox(τ^N, exp(-sigma*1.0); atol=1e-12)
    @test isapprox(L_layer, volume_radiance_finite(h, sigma, 1.0); rtol=0.01)  # O(σΔ) 離散化誤差

    @printf("Volume/Feynman-Kac bridge: sigma=%.1f h=%.1f L_inf=h/sigma=%.4f, L(D=1)=%.5f, free-flight E[X]=1/sigma=%.3f memoryless; layered Ray-march -> continuous integral\n",
            sigma, h, volume_radiance_infinite(h,sigma), L1, 1/sigma)
end
