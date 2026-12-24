# julia --startup-file=no experiments/optimal_stopping_american.jl
# アメリカンオプション/LSMC の最適停止を、割引き付き対称木 (T=2) の
# Snell 包絡線 (後ろ向き DP) で exact 検算する。RR/打ち切りの「いつ止めるか」の
# 理論的上限だが、目的はペイオフ最大化であり補償 RR の Var×Cost 改善とは別問題。
using Test, Printf

# 対称 ±1 ステップ, 開始 0, 割引 delta, プット g(s)=max(K-s,0)。
# 遷移は p=1/2 の対称木。後ろ向きに V=max(行使 g, 継続 delta*E[V_next])。
@testset "Optimal stopping Snell envelope on a discounted symmetric tree" begin
    delta = 9//10
    K = 2
    g(s) = max(K - s, 0)

    # 満期 T=2 の状態 s=-2,0,2。
    V2 = Dict(-2 => g(-2), 0 => g(0), 2 => g(2))
    @test V2[-2] == 4
    @test V2[0] == 2
    @test V2[2] == 0

    # t=1, s=1: 行使 1, 継続 delta*(g(2)+g(0))/2 = 9/10 -> 行使。
    cont_1 = delta * (V2[2] + V2[0]) / 2
    @test cont_1 == 9//10
    V1_up = max(g(1), cont_1)
    @test g(1) == 1
    @test V1_up == 1

    # t=1, s=-1: 行使 3, 継続 delta*(g(0)+g(-2))/2 = 27/10 -> 行使 (3)。
    cont_dn = delta * (V2[0] + V2[-2]) / 2
    @test cont_dn == 27//10
    V1_dn = max(g(-1), cont_dn)
    @test g(-1) == 3
    @test V1_dn == 3

    # t=0, s=0: 行使 2, 継続 delta*(V1_up+V1_dn)/2 = 9/5 -> 今止める (2)。
    cont_0 = delta * (V1_up + V1_dn) / 2
    @test cont_0 == 9//5
    V0 = max(g(0), cont_0)
    @test g(0) == 2
    @test V0 == 2

    # ヨーロピアン (満期まで保有) の割引期待ペイオフ = delta^2 * E[g(S2)]。
    # 4 経路 ++,+-,-+,-- の g は 0,2,2,4 で平均 2。
    eu_payoff = (0 + 2 + 2 + 4) / 4
    @test eu_payoff == 2
    european_pv = delta^2 * eu_payoff
    @test european_pv == 81//50          # 1.62
    # 早期行使プレミアム。
    @test V0 - european_pv == 19//50     # 0.38

    @printf("American V0=%s, European PV=%s, early-exercise premium=%s; stop at t=0\n",
            string(V0), string(european_pv), string(V0 - european_pv))
end
