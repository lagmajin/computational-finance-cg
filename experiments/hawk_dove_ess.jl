# julia --startup-file=no experiments/hawk_dove_ess.jl
# Hawk-Dove (タカ・ハト) 進化ゲームと ESS (進化的に安定な戦略) exact core。
# 資源価値 V、争いの傷害コスト C。
#   H vs H: 勝者 V・敗者 -C を期待して (V-C)/2;  H vs D: タカ V, ハト 0;  D vs D: V/2。
# タカ比率 p のランダム対戦で期待適応度:
#   W_H = p(V-C)/2 + (1-p)V,  W_D = (1-p)V/2。
#   W_H - W_D = (V - pC)/2。
# V<C の混合 ESS は無差別条件 W_H=W_D から p*=V/C (<1)。p<p* ならタカ有利で増え、
# p>p* ならタカ不利で減る (侵入に対して安定)。V>=C なら H vs H でも損をせずタカ優勢、p*=1。
# mixed_strategy_nash (無差別 p=V/C)・nash_prisoners_dilemma (PD は支配戦略、Hawk-Dove は
# Chicken/雪合戦型)・cournot/bertrand (別の均衡) と、hardy_weinberg/galton_watson/sir
# (人口頻度・進化/感染動態) に接続。ESS は合理的選択ではなく侵入安定性による進化的精緻化。
using Test, Printf

hh_payoff(V, C) = (V - C)/2
dd_payoff(V) = V/2
hawk_fitness(p, V, C) = p*hh_payoff(V, C) + (1-p)*V
dove_fitness(p, V) = (1-p)*dd_payoff(V)
fitness_diff(p, V, C) = (V - p*C)/2
ess_hawk_fraction(V, C) = V < C ? V/C : 1//1

@testset "Hawk-Dove ESS: mixed p=V/C, invasion stability, Hawk dominance" begin
    # V<C: 混合 ESS p*=1/2。
    V, C = 2//1, 4//1
    @test hh_payoff(V, C) == -1
    @test dd_payoff(V) == 1
    pstar = ess_hawk_fraction(V, C)
    @test pstar == 1//2

    # 無差別条件: p* で W_H=W_D。
    @test hawk_fitness(pstar, V, C) == dove_fitness(pstar, V)
    @test fitness_diff(pstar, V, C) == 0

    # ESS の侵入安定性: p<p* ではタカ有利 (diff>0)、p>p* ではタカ不利 (diff<0)。
    @test fitness_diff(1//4, V, C) == 1//2
    @test fitness_diff(3//4, V, C) == -1//2
    @test hawk_fitness(1//4, V, C) > dove_fitness(1//4, V)
    @test hawk_fitness(3//4, V, C) < dove_fitness(3//4, V)

    # V>=C: H vs H でも正の利得、タカは全 p で他を上回り ESS は p=1。
    V2, C2 = 4//1, 2//1
    @test hh_payoff(V2, C2) == 1
    @test ess_hawk_fraction(V2, C2) == 1
    for p in (0//1, 1//2, 1//1)
        @test fitness_diff(p, V2, C2) > 0
    end
    @test fitness_diff(1//1, V2, C2) == 1

    @printf("Hawk-Dove: V=%s C=%s -> mixed ESS p*=V/C=%s with W_H=W_D=%s; W_H-W_D=(V-pC)/2 stable; V>=C -> Hawk dominant p*=1\n",
            string(V), string(C), string(pstar), string(hawk_fitness(pstar, V, C)))
end
