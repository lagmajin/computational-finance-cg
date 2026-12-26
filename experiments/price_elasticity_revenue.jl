# julia --startup-file=no experiments/price_elasticity_revenue.jl
# 価格弾力性と総収入テスト (microeconomics) の exact core。
# 線形需要 P=a-bQ, Q=(a-P)/b。価格弾力性 ε=-(dQ/dP)(P/Q)=P/(a-P)。
#   |ε|<1 非弾力: 価格上昇で収入 PQ は増える (P と R が同方向)。
#   |ε|>1 弾力:   価格上昇で収入は減る (逆方向)。
#   |ε|=1 単位弾力: 収入最大 (線形需要の中点 P=a/2, Q=a/(2b))。
# monopoly_dwl.jl (市場力・DWL), tax_incidence_pass_through.jl (税楔・pass-through),
# cobb_douglas_demand.jl (消費者選択) とは別の、需要曲線上の弾力性-収入関係の基本結果。
using Test, Printf

demand_Q(a, b, P) = (a - P) / b
elasticity(a, P) = P / (a - P)          # 線形 P=a-bQ の |dQ/dP * P/Q| = P/(a-P)
revenue(a, b, P) = P * demand_Q(a, b, P)

@testset "Price elasticity and total revenue test" begin
    # a=10, b=1, 需要 Q=10-P。
    a, b = 10//1, 1//1

    # 中点 P=5,Q=5 で単位弾力・収入最大 25。
    Pmid = a/2
    Qmid = demand_Q(a, b, Pmid)
    @test Pmid == 5
    @test Qmid == 5
    @test elasticity(a, Pmid) == 1
    @test revenue(a, b, Pmid) == 25

    # P=6,Q=4: ε=3/2 (弾力的), 収入 24 (<25)。
    Ph, Qh = 6//1, demand_Q(a, b, 6//1)
    @test Qh == 4
    @test elasticity(a, Ph) == 3//2
    @test revenue(a, b, Ph) == 24
    @test elasticity(a, Ph) > 1

    # P=4,Q=6: ε=2/3 (非弾力的), 収入 24 (<25)。
    Pl, Ql = 4//1, demand_Q(a, b, 4//1)
    @test Ql == 6
    @test elasticity(a, Pl) == 2//3
    @test revenue(a, b, Pl) == 24
    @test elasticity(a, Pl) < 1

    # 収入は中点で最大: 両側の価格から中点へ近づくと増加する。
    @test revenue(a, b, Ph) < revenue(a, b, Pmid)
    @test revenue(a, b, Pl) < revenue(a, b, Pmid)
    @test revenue(a, b, 7//1) < revenue(a, b, Pmid)
    @test revenue(a, b, 3//1) < revenue(a, b, Pmid)

    # 総収入テスト: 弾力的域では減価 (P 下げ) が増収、非弾力域では増価が増収。
    # P=6 (弾力) で 1 下げると収入増、P=4 (非弾力) で 1 上げると収入増。
    @test revenue(a, b, 5//1) > revenue(a, b, 6//1)   # 弾力域: 減価増収
    @test revenue(a, b, 5//1) > revenue(a, b, 4//1)   # 非弾力域: 増価増収

    @printf("Elasticity/revenue: demand P=%s-%sQ; P=6 eps=%s R=%s (elastic), midpoint P=5 eps=1 R=%s max; P=4 eps=%s R=%s (inelastic)\n",
            string(a), string(b), string(elasticity(a,6//1)), string(revenue(a,b,6//1)),
            string(revenue(a,b,5//1)), string(elasticity(a,4//1)), string(revenue(a,b,4//1)))
end
