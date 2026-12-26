# julia --startup-file=no experiments/kelly_geometric_growth.jl
# 投資 Kelly / 幾何学的成長・ボラティリティ・ドラッグ・分数 Kelly の exact core。
# kelly_ce_kl_optimum.jl が IS 混合重み q*=a/μ の対数最適 (KL/Gibbs) なら、こちらは
# 資産ポジション f の期待対数/幾何成長 g(f)≈fμ - f²σ²/2 と最適 f*=μ/σ²。
# 算術平均 μ に対し幾何平均は分散の半分だけ引かれ (volatility drag)、分数 Kelly は
# 成長を少し犠牲に分散/ドローダウンを大きく下げる。CARA/Markowitz/制御変量と同じ μ-σ² 代数。
using Test, Printf

# 平均 μ, 分散 v=σ² の資産に f 割合を投資したときの近似幾何成長率。
geo_growth(f, μ, v) = f*μ - f^2*v/2
kelly_fraction(μ, v) = μ / v
kelly_max_growth(μ, v) = μ^2 / (2v)

@testset "Investment Kelly: growth optimum, vol drag, fractional Kelly" begin
    # exact Rational toy: μ=1/20, σ²=1/10 -> f*=1/2, g*=1/80。
    μ, v = 1//20, 1//10
    fstar = kelly_fraction(μ, v)
    @test fstar == 1//2
    @test geo_growth(fstar, μ, v) == 1//80
    @test kelly_max_growth(μ, v) == 1//80

    # ボラティリティ・ドラッグ: 全面投資 f=1 の幾何成長 ≈ μ - σ²/2。
    @test geo_growth(1, μ, v) == μ - v/2

    # 分数 Kelly c=1/2 (f=f*/2=1/4): 成長 g=3/320 は g*=1/80=4/320 の 3/4 を保つ一方、
    # 分散項 f²σ²/2 は f² に比例し 1/80 -> 1/320 (c²=1/4) に減る (ドローダウン/リスク低減)。
    f_half = fstar * (1//2)
    @test f_half == 1//4
    g_half = geo_growth(f_half, μ, v)
    @test g_half == 3//320
    @test g_half < kelly_max_growth(μ, v)
    risk_full = fstar^2 * v / 2
    risk_half = f_half^2 * v / 2
    @test risk_full == 1//80
    @test risk_half == 1//320
    @test risk_half == risk_full / 4

    # f* が成長最大: f* 前後で g は下がる (凹, 二次導関数 -v<0)。
    @test geo_growth(fstar*(3//4), μ, v) < geo_growth(fstar, μ, v)
    @test geo_growth(fstar*(5//4), μ, v) < geo_growth(fstar, μ, v)

    # μ=0 なら f*=0 (エッジなしに賭けない)。
    @test kelly_fraction(0, v) == 0

    @printf("Investment Kelly: mu=%s sigma2=%s f*=mu/sigma2=%s g*=%s; half-Kelly f=%s g=%s (<g*) variance term quartered; vol drag ~ sigma2/2\n",
            string(μ), string(v), string(fstar), string(kelly_max_growth(μ,v)),
            string(f_half), string(g_half))
end
