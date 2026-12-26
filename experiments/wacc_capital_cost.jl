# julia --startup-file=no experiments/wacc_capital_cost.jl
# WACC (加重平均資本コスト) と節税効果の exact core (コーポレート・ファイナンス)。
# E=自己資本, D=負債, V=E+D, Re=株主資本コスト, Rd=負債コスト, T=法人税率:
#   WACC = (E/V) Re + (D/V) Rd (1-T)。
# 負債利子 Rd は税控除で Rd(1-T) に下がる (tax shield)。Re は CAPM
# (capm_sml_alpha.jl) の SML で決まりうる。Markowitz/CAPM/CS の μ-σ²・β 代数を
# 資本構成と割引率へ接続する。
using Test, Printf

wacc(E, D, Re, Rd, T) = (E//(E+D))*Re + (D//(E+D))*Rd*(1-T)
wacc_notax(E, D, Re, Rd) = (E//(E+D))*Re + (D//(E+D))*Rd

@testset "WACC: weighted capital cost and interest tax shield" begin
    # E=60, D=40, Re=1/10, Rd=1/20, T=1/4。
    E, D = 60, 40
    V = E + D
    Re, Rd, T = 1//10, 1//20, 1//4
    @test E//V == 3//5
    @test D//V == 2//5

    # 税引後負債コスト Rd(1-T)=3/80。
    @test Rd*(1-T) == 3//80

    # WACC = 3/50 + 3/200 = 3/40 = 0.075。
    W = wacc(E, D, Re, Rd, T)
    @test W == 3//40

    # 法人税なし (T=0) の WACC=2/25=0.08 より節税で低い。
    W0 = wacc_notax(E, D, Re, Rd)
    @test W0 == 2//25
    @test W < W0

    # 負債コスト Rd が低いほど WACC は下がる (他条件一定)。
    @test wacc(E, D, Re, 1//40, T) < W

    # 自己資本コスト Re (CAPM/SML と連動) が上がると WACC は上がる。
    @test wacc(E, D, 3//20, Rd, T) > W

    @printf("WACC: E=%s D=%s Re=%s Rd=%s T=%s -> E/V=%s D/V=%s after-tax Rd=%s WACC=%s (no-tax %s, tax shield lowers discount rate)\n",
            string(E), string(D), string(Re), string(Rd), string(T),
            string(E//V), string(D//V), string(Rd*(1-T)), string(W), string(W0))
end
