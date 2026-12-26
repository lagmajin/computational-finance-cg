# julia --startup-file=no experiments/risk_parity_erc.jl
# リスク・パリティ / 等リスク寄与 (ERC) の exact core (2 資産・相関ゼロ単純版)。
# Markowitz 平均-分散 (markowitz_frontier.jl) が期待リターン μ と共分散からタンジェンシーを
# 求めるのに対し、リスク・パリティはリターン予測を使わず「各資産のリスク寄与を等しく」配分する。
# 相関ゼロ・標準偏差 σ1,σ2 のとき ERC 条件 w1 σ1 = w2 σ2 (w1+w2=1) から
#   w1 = σ2/(σ1+σ2),  w2 = σ1/(σ1+σ2)  (低ボラ資産に多く配分)。
# Neyman sqrt(v/c) 配分・ESS/Kish の逆分散重み・Amdahl の並列割当と同じ「リスク/分散に応じた配分」族。
using Test, Printf

# 相関ゼロ 2 資産の ERC 重み (σ は標準偏差, Rational)。
erc_weights_zero_corr(σ1, σ2) = (σ2/(σ1+σ2), σ1/(σ1+σ2))
risk_contribution_uncorr(w, σ) = w*σ   # RC_i ∝ w_i σ_i (共分散ゼロでは w_i^2 σ_i^2 のルート)

@testset "Risk parity: equal risk contribution weights" begin
    # σ1=2, σ2=1 (資産1 が高ボラ)。ERC: w1=1/3, w2=2/3。
    σ1, σ2 = 2//1, 1//1
    w1, w2 = erc_weights_zero_corr(σ1, σ2)
    @test w1 == 1//3
    @test w2 == 2//3
    @test w1 + w2 == 1

    # 等リスク寄与: w1 σ1 = w2 σ2 = 2/3。
    @test risk_contribution_uncorr(w1, σ1) == risk_contribution_uncorr(w2, σ2)
    @test risk_contribution_uncorr(w1, σ1) == 2//3

    # 高ボラ資産1 の重みは低ボラ資産2 より小さい (1/3 < 2/3)。
    @test σ1 > σ2
    @test w1 < w2

    # 等金額重み 1/2,1/2 ではリスク寄与が等しくない (1 vs 1/2)。ERC への調整方向を確認。
    eq1, eq2 = 1//2, 1//2
    @test risk_contribution_uncorr(eq1, σ1) != risk_contribution_uncorr(eq2, σ2)
    @test risk_contribution_uncorr(eq1, σ1) > risk_contribution_uncorr(eq2, σ2)  # 1 > 1/2
    # ERC は高ボラ資産1 を 1/2 -> 1/3 に下げ、低ボラ資産2 を 1/2 -> 2/3 に上げる。
    @test w1 < eq1 && w2 > eq2

    # 同ボラなら等重み。
    a, b = erc_weights_zero_corr(3, 3)
    @test a == b == 1//2
    @test risk_contribution_uncorr(a, 3) == risk_contribution_uncorr(b, 3)

    # 一般の相関 c12>0 では ERC は数値解 (w1(Σw)_1=w2(Σw)_2) になり、この単純閉形式は c12=0 のみ。
    # ここでは exact Rational が得られる無相関 2 資産で基礎構造を固定する。

    @printf("Risk parity ERC (uncorr): sigma1=%s sigma2=%s -> w1=%s w2=%s; RC w1*s1=%s = w2*s2=%s; shifts from equal-weight toward low-vol asset\n",
            string(σ1), string(σ2), string(w1), string(w2),
            string(risk_contribution_uncorr(w1,σ1)), string(risk_contribution_uncorr(w2,σ2)))
end
