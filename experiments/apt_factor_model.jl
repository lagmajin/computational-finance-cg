# julia --startup-file=no experiments/apt_factor_model.jl
# APT (Arbitrage Pricing Theory) 多因子モデル exact core。
# 期待収益 E[r_i] = r_f + Σ_j β_ij λ_j (β=因子感度, λ=因子リスクプレミアム)。
# 無裁定な線形価格付け: 因子感度 β が同じ資産/ポートフォリオは同じ期待収益を持ち、
# ゼロ β・ゼロコストのポートフォリオ期待収益は 0。
# capm_sml_alpha (単一市場因子) の多因子版。markowitz_frontier / risk_parity_erc /
# information_ratio_breadth と接続。完全分散・因子構造・無裁定を仮定した規範的 toy。
using Test, Printf

apt_expected(rf, lambdas, betas) = rf + sum(betas[j]*lambdas[j] for j in eachindex(lambdas); init=0)

@testset "APT: linear multi-factor expected returns and no-arbitrage" begin
    rf = 1//20          # 5%
    λ1 = 1//25          # 4%
    λ2 = 1//50          # 2%
    lambdas = [λ1, λ2]

    # 資産 A: β=(1, 1/2) -> 1/20+1/25+1/100 = 1/10。
    βA = [1//1, 1//2]
    EA = apt_expected(rf, lambdas, βA)
    @test EA == 1//10

    # 資産 B: β=(1/2, 1) -> 1/20+1/50+1/50 = 9/100。
    βB = [1//2, 1//1]
    EB = apt_expected(rf, lambdas, βB)
    @test EB == 9//100

    # 全 β=0 なら期待収益は安全利子率。
    @test apt_expected(rf, lambdas, [0//1, 0//1]) == rf

    # 無裁定の線形性: A,B を半分ずつのポートフォリオの β と期待収益は平均。
    w = 1//2
    βp = [w*βA[j] + w*βB[j] for j in 1:2]
    Ep = w*EA + w*EB
    @test βp[1] == (1 + 1//2)/2
    @test βp[2] == (1//2 + 1)/2
    @test Ep == apt_expected(rf, lambdas, βp)
    @test Ep == (EA + EB)/2

    @printf("APT: rf=%s lambda=%s,%s; E[A beta=(1,1/2)]=%s, E[B beta=(1/2,1)]=%s; zero-beta=rf, linear no-arbitrage portfolio pricing\n",
            string(rf), string(λ1), string(λ2), string(EA), string(EB))
end
