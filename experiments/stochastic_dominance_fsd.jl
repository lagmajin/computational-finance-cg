# julia --startup-file=no experiments/stochastic_dominance_fsd.jl
# 1次確率的優位 (FSD) の exact core。平均-分散 (Markowitz) のように分散/共分散を
# 必要とせず、CDF の順序だけで「すべての増加的効用関数に対して Q が P より好まれる」
# ことを特徴づける。金融のポートフォリオ選択・保険・政策評価の古典的基準で、
# convex_order_comonotonic.jl (2次/リスク回避・等平均) の1次版 (平均非等しい・増加的効用)。
# VaR/ES/CVaR が特定のリスク尺度なのに対し、FSD は分布全体に依存する頑健な順序。
using Test, Printf

cdf(vals, probs, t) = sum((vals[i] <= t) ? probs[i] : 0//1 for i in eachindex(vals))

# Q が P を FSD 支配: F_Q(t) <= F_P(t) が全 t (Q は低い値の質量が小さい)。
q_dominates_p(vals, P, Q) =
    all(cdf(vals, Q, t) <= cdf(vals, P, t) for t in vals)

eu(vals, probs, u) = sum(probs[i] * u(vals[i]) for i in eachindex(vals))

@testset "First-order stochastic dominance: CDF order and increasing utility" begin
    vals = (0//1, 1//1, 2//1)

    # P: 低・中に質量、Q: 中・高に質量 (Q が高い方へシフト)。
    P = (1//2, 1//2, 0//1)
    Q = (0//1, 1//2, 1//2)

    # CDF は全 t で F_Q <= F_P。
    for t in vals
        @test cdf(vals, Q, t) <= cdf(vals, P, t)
    end
    @test cdf(vals, P, 0) == 1//2
    @test cdf(vals, P, 1) == 1
    @test cdf(vals, Q, 0) == 0
    @test cdf(vals, Q, 1) == 1//2

    # FSD 支配の判定。
    @test q_dominates_p(vals, P, Q) == true    # Q ≽_FSD P
    @test q_dominates_p(vals, Q, P) == false

    # すべての増加的効用で E_Q[u] >= E_P[u] (ここでは u=x と x^2, x>=0 で増加)。
    @test eu(vals, Q, x -> x) == 3//2
    @test eu(vals, P, x -> x) == 1//2
    @test eu(vals, Q, x -> x^2) == 5//2
    @test eu(vals, P, x -> x^2) == 1//2
    @test eu(vals, Q, x -> x) >= eu(vals, P, x -> x)
    @test eu(vals, Q, x -> x^2) >= eu(vals, P, x -> x^2)

    # 交差する CDF: R は両端 (0 と 2)、S は中央 (1)。どちらも FSD 支配しない。
    R = (1//2, 0//1, 1//2)
    S = (0//1, 1//1, 0//1)
    # t=0: F_R=1/2 > F_S=0 (R が低い裾を持つ); t=1: F_R=1/2 < F_S=1 (S が中央に集中)。
    @test cdf(vals, R, 0) == 1//2
    @test cdf(vals, S, 0) == 0
    @test cdf(vals, R, 1) == 1//2
    @test cdf(vals, S, 1) == 1
    @test q_dominates_p(vals, R, S) == false   # S は R を支配しない (t=0 で F_S<=F_R が破れる)
    @test q_dominates_p(vals, S, R) == false   # R も S を支配しない (t=1 で F_R<=F_S が破れる)

    # 同一分布は FSD 順序を満たす (弱い支配)。
    @test q_dominates_p(vals, P, P) == true

    @printf("FSD: shifted Q CDF <= P at all t (means %s vs %s, E[x^2] %s vs %s); crossing R/S neither dominates (CDF cross at t=0,1)\n",
            string(eu(vals,P,x->x)), string(eu(vals,Q,x->x)),
            string(eu(vals,P,x->x^2)), string(eu(vals,Q,x->x^2)))
end
