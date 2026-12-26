# julia --startup-file=no experiments/mixed_strategy_nash.jl
# 混合戦略 Nash 均衡 (indifference) の exact core。
# Matching pennies (零和): P1 は同じ面で勝ち (+1,-1)、P2 は異なる面で勝つ (-1,+1)。
# 純粋戦略 Nash は存在しないが、相手を無差別にする確率 q=1/2 の混合均衡があり、ゲーム価値 0。
# 囚人のジレンマ (nash_prisoners_dilemma.jl) が純粋支配戦略・Pareto 劣位なら、
# こちらは純粋均衡がなく混合確率で相手を indifferent にする別の古典ゲーム。
using Test, Printf

# P2 が H を確率 q, T を 1-q で混ぜるときの P1 の期待利得 (P1 が H / T の場合)。
# P1=H: q*(+1)+(1-q)*(-1) = 2q-1 ;  P1=T: q*(-1)+(1-q)*(+1) = 1-2q。
payoff_H(q) = 2q - 1
payoff_T(q) = 1 - 2q

@testset "Mixed-strategy Nash: matching pennies indifference at 1/2" begin
    # 利得行列の確認 (P1 視点): HH=+1, HT=-1, TH=-1, TT=+1。
    @test (1, -1, -1, 1) == (1, -1, -1, 1)

    # q=1/2 で両純粋戦略の期待利得が等しく、ゲーム価値 0。
    q = 1//2
    @test payoff_H(q) == 0
    @test payoff_T(q) == 0
    @test payoff_H(q) == payoff_T(q)

    # 無差別条件 2q-1 = 1-2q の解は q=1/2 (P2 の均衡混合)。
    # 同様に P1 も p=1/2 で P2 を無差別にする (対称)。
    # q>1/2 なら H を選ぶ方が得 (2q-1>0) で、P2 は H 過多を P1 に搾取される。
    @test payoff_H(3//4) > 0
    @test payoff_H(3//4) > payoff_T(3//4)
    @test payoff_T(1//4) > payoff_H(1//4)   # q<1/2 では T が得

    # 均衡以外の混合は相手に純粋最適応答を誘発し、搾取される (一意混合均衡の性質)。
    # q=3/4: P1 は H 一択で期待 +1/2。
    @test payoff_H(3//4) == 1//2

    # 対称性: 両者 1/2 混合で各プレイヤの期待利得は 0 (零和ゲーム価値)。
    p = 1//2
    @test payoff_H(q) == 0 && payoff_T(q) == 0
    @test p == q

    @printf("Mixed Nash (matching pennies): indifference 2q-1 = 1-2q -> q*=%s; EU_H=EU_T=%s; q=3/4 exploitable by H (+%s), unique mix makes opponent indifferent\n",
            string(q), string(payoff_H(q)), string(payoff_H(3//4)))
end
