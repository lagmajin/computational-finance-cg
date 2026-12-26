# julia --startup-file=no experiments/nash_prisoners_dilemma.jl
# 囚人のジレンマ (Prisoner's dilemma) の支配戦略・Nash 均衡・Pareto 非効率の exact core。
# 2x2 同時ゲームで協調 C / 離反 D。T>R>P>S かつ 2R>T+S のとき D が厳密支配戦略で、
# (D,D) が唯一の Nash 均衡だが (C,C) の方が両者に良い。Vickrey オークション
# (auction_revenue_equivalence.jl) がメカニズム/収益同等なら、こちらは非協力ゲームの均衡。
using Test, Printf

# 利得行列 (P1, P2)。行=P1 戦略, 列=P2 戦略。
#            P2=C      P2=D
# P1=C      (R,R)     (S,T)
# P1=D      (T,S)     (P,P)
const R, S, T, P = 3, 0, 5, 1
payoff = Dict(
    (:C,:C) => (R,R),
    (:C,:D) => (S,T),
    (:D,:C) => (T,S),
    (:D,:D) => (P,P),
)

p1_payoff(a1, a2) = payoff[(a1,a2)][1]
p2_payoff(a1, a2) = payoff[(a1,a2)][2]

@testset "Prisoner's dilemma: dominant defection, Nash (D,D), Pareto inferior" begin
    # 標準的な順序 T>R>P>S と 2R>T+S (協調の方が総合利得が高い)。
    @test T > R > P > S
    @test 2R > T + S

    # 支配戦略: P2 が C でも D でも、P1 は D が C より高い。
    @test p1_payoff(:D,:C) > p1_payoff(:C,:C)   # T=5 > R=3 (P2=C)
    @test p1_payoff(:D,:D) > p1_payoff(:C,:D)   # P=1 > S=0 (P2=D)
    # 対称なので P2 も D が支配的。
    @test p2_payoff(:C,:D) > p2_payoff(:C,:C)   # T=5 > R=3 (P1=C, P2 が D)
    @test p2_payoff(:D,:D) > p2_payoff(:D,:C)   # P=1 > S=0 (P1=D, P2 が D)

    # 唯一の純粋 Nash 均衡 (D,D): 両者とも単独で C に変えても利得は下がる。
    @test p1_payoff(:D,:D) == P
    @test p1_payoff(:C,:D) < p1_payoff(:D,:D)   # 0 < 1: P1 が D->C へ変更すると悪化
    @test p2_payoff(:D,:C) < p2_payoff(:D,:D)   # 0 < 1: P2 が D->C へ変更すると悪化

    # (C,C) は Nash ではない: 各プレイヤは D へ逸脱して 3->5 に改善できる。
    @test p1_payoff(:C,:C) == R
    @test p1_payoff(:D,:C) > p1_payoff(:C,:C)   # 5 > 3: 片側逸脱の誘惑
    @test p2_payoff(:C,:D) > p2_payoff(:C,:C)

    # それでも (C,C) は (D,D) より Pareto 優位 (両者 3 > 1)。
    @test p1_payoff(:C,:C) > p1_payoff(:D,:D)
    @test p2_payoff(:C,:C) > p2_payoff(:D,:D)
    @test 2R > 2P                                # 総利得 6 > 2

    # 協調ゲームのジレンマ構造を数値で固定。
    @test (p1_payoff(:C,:C), p1_payoff(:D,:C), p1_payoff(:C,:D), p1_payoff(:D,:D)) == (3,5,0,1)

    @printf("Prisoner's dilemma: T=%s>R=%s>P=%s>S=%s; D strictly dominant, unique Nash (D,D)=(%s,%s), but (C,C)=(%s,%s) Pareto better; defection gain %s->%s vs cooperation\n",
            T, R, P, S, P, P, R, R, R, T)
end
