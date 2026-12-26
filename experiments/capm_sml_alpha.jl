# julia --startup-file=no experiments/capm_sml_alpha.jl
# CAPM / 証券市場線 SML / α の exact core（Markowitz 平均-分散の後の均衡価格付け）。
# 分散共分散から β=Cov(Ri,Rm)/Var(Rm) を定め、期待リターンは SML
#   E[Ri] = Rf + β (E[Rm]-Rf)
# に乗る。α = 実現/予想平均 - SML 期待 で、ゼロなら公正、正なら SML より高く割安。
# β=Cov/Var の代数は hedge_ratio_basis_risk.jl / control_variate_linear.jl /
# markowitz_frontier.jl と共通だが、ここは均衡期待リターンと α による価格評価が新規。
using Test, Printf

beta_capm(cov_im, var_m) = cov_im / var_m
sml_expected(beta, rf, erm) = rf + beta*(erm - rf)
jensen_alpha(actual_mean, beta, rf, erm) = actual_mean - sml_expected(beta, rf, erm)

@testset "CAPM: beta, SML linearity, equilibrium alpha" begin
    # 厳密 Rational toy: Rf=1/20 (5%), E[Rm]=3/20 (15%), market premium=1/10 (10%)。
    rf, erm = 1//20, 3//20
    premium = erm - rf
    @test premium == 1//10

    # 市場 Var=4, Cov(i,m)=2 -> β=1/2。
    var_m, cov_im = 4, 2
    b = beta_capm(cov_im, var_m)
    @test b == 1//2

    # SML 期待: β=1/2 -> 10%; β=1 -> E[Rm]=15%; β=0 -> Rf; β=3/2 -> 20%。
    @test sml_expected(1//2, rf, erm) == 1//10
    @test sml_expected(1, rf, erm) == erm
    @test sml_expected(0, rf, erm) == rf
    @test sml_expected(3//2, rf, erm) == 1//5

    # α: 12% は SML(10%) より高く正 α=+1/50 (割安/超過期待)、8% は -1/50、公正 10% は 0。
    @test jensen_alpha(3//25, 1//2, rf, erm) == 1//50
    @test jensen_alpha(2//25, 1//2, rf, erm) == -1//50
    @test jensen_alpha(1//10, 1//2, rf, erm) == 0

    # SML は β に線形 (2資産の期待を β で加重しても SML 上)。
    b1, b2 = 1//2, 3//2
    e1, e2 = sml_expected(b1, rf, erm), sml_expected(b2, rf, erm)
    w = 1//4
    bp = w*b1 + (1-w)*b2
    ep = w*e1 + (1-w)*e2
    @test ep == sml_expected(bp, rf, erm)

    # β は共分散/分散。完全連動なら β=1 (市場自身)。
    @test beta_capm(4, 4) == 1

    @printf("CAPM/SML: Rf=%s E[Rm]=%s premium=%s beta=%s -> E[Ri]=%s; alpha at 12%%=%s, at 8%%=%s\n",
            string(rf), string(erm), string(premium), string(b),
            string(sml_expected(b, rf, erm)),
            string(jensen_alpha(3//25, b, rf, erm)),
            string(jensen_alpha(2//25, b, rf, erm)))
end
