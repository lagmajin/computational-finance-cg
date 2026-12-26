# julia --startup-file=no experiments/cournot_duopoly.jl
# Cournot 複占 (数量競争) の Nash 均衡 exact core。
# 線形需要 P=a-bQ, Q=q1+q2; 各企業 一定限界費用 c, 利潤 (P-c) qi。
# 最適反応 q_i=(a-c-b q_j)/(2b)。対称 Nash q1=q2=q* で
#   q*=(a-c)/(3b), Q*=2(a-c)/(3b), P*=(a+2c)/3, 企業利潤=(a-c)^2/(9b)。
# monopoly_dwl.jl (単独独占・市場力) と nash_prisoners_dilemma.jl / mixed_strategy_nash.jl
# (離散ゲーム) の間にある、連続数量の寡占均衡。Vickrey オークションと並ぶ市場メカニズム古典。
using Test, Printf

cournot_qstar(a, b, c) = (a - c) // (3*b)
cournot_price(a, c) = (a + 2c) // 3
cournot_profit(a, b, c) = (a - c)^2 // (9*b)
best_response(a, b, c, qj) = (a - c - b*qj) / (2b)

@testset "Cournot duopoly: symmetric quantity Nash equilibrium" begin
    # a=10, b=1, c=2 (monopoly_dwl toy と同じ需要・費用で比較)。
    a, b, c = 10, 1, 2
    qs = cournot_qstar(a, b, c)
    @test qs == 8//3

    # 両社数量・総量・価格。
    q1 = q2 = qs
    Q = q1 + q2
    P = cournot_price(a, c)
    @test Q == 16//3
    @test P == 14//3

    # 対称最適反応: q_j=8/3 に対する BR が 8/3。
    @test best_response(a, b, c, qs) == qs

    # 利潤 (P-c) q = (a-c)^2/(9b)=64/9。
    @test (P - c) * qs == 64//9
    @test cournot_profit(a, b, c) == 64//9

    # 独占 (monopoly_dwl: Q=4, P=6, 利潤16) より競争的: 数量↑・価格↓・合計利潤↓。
    Q_mono, P_mono, profit_mono = 4, 6, 16
    @test Q > Q_mono
    @test P < P_mono
    @test 2*cournot_profit(a, b, c) < profit_mono

    # 限界費用 c が上がると均衡数量は減る。
    @test cournot_qstar(a, b, 4) < qs

    @printf("Cournot: a=%s b=%s c=%s -> q*=%s each, Q=%s, P=%s, profit/ firm=%s; vs monopoly Q=4 P=6 profit=16 (competition raises Q, lowers P/profit)\n",
            string(a), string(b), string(c), string(qs), string(Q), string(P),
            string(cournot_profit(a,b,c)))
end
