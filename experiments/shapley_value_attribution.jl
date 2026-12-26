# julia --startup-file=no experiments/shapley_value_attribution.jl
# Shapley 値 (協力ゲームの公理的配分) exact core。
# 非協力ゲーム (mixed_strategy_nash / prisoners_dilemma / cournot / bertrand / hawk_dove) が
# 戦略的均衡を扱うのに対し、Shapley 値は提携の価値 v(S) を各プレイヤーの限界貢献の平均で
# 公正に配分する。順列 π でプレイヤー i が加入する直前の提携を Pred とすると
#   φ_i = (1/n!) Σ_π [ v(Pred∪{i}) - v(Pred) ]。
# 効率性 Σφ_i=v(N)、対称性、dummy、加法性を満たす。Shapley-Shubik 投票力指数や
# 機械学習の SHAP 特徴量帰着、MC の分散/コスト配分 (neyman/IS/control variate)、
# レンダリングの画素分散・光/経路寄与の帰着にも通じる。
using Test, Printf

function shapley_value(n, v, perms)
    phi = [0//1 for _ in 1:n]
    for pi in perms
        pred = 0
        for i in pi
            bit = 1 << (i-1)
            before = v(pred)
            after = v(pred | bit)
            phi[i] += after - before   # 限界貢献; 最後に n! で割る
            pred |= bit
        end
    end
    return phi ./ length(perms)
end

@testset "Shapley value: efficiency, additivity/dummy, symmetry, Shapley-Shubik power" begin
    perms = [[1,2,3],[1,3,2],[2,1,3],[2,3,1],[3,1,2],[3,2,1]]
    full = (1 << 3) - 1   # mask 7 = 全員

    # 加法/dummy ゲーム v(S)=Σ w_i: 限界貢献は常に w_i、φ=[1,2,3]。
    w = [1, 2, 3]
    v_add(mask) = sum(w[i] for i in 1:3 if (mask & (1 << (i-1))) != 0; init=0)
    phi_add = shapley_value(3, v_add, perms)
    @test phi_add == [1, 2, 3]
    @test sum(phi_add) == v_add(full)   # 効率性 = 総提携価値 6

    # 重み付き投票 [3,1,1], 定足数 4 (Shapley-Shubik)。勝利提携は {1,2},{1,3},{1,2,3}。
    # 6 順列の枢軸プレイヤー: 1 が 4 回、2 が 1 回、3 が 1 回 -> φ=[2/3,1/6,1/6]。
    weights = [3, 1, 1]
    quota = 4
    v_vote(mask) = (sum(weights[i] for i in 1:3 if (mask & (1 << (i-1))) != 0; init=0) >= quota) ? 1 : 0
    phi_v = shapley_value(3, v_vote, perms)
    @test phi_v == [2//3, 1//6, 1//6]
    @test sum(phi_v) == 1
    @test sum(phi_v) == v_vote(full)    # 効率性 (大提携は勝利)

    # 対称性: 過半数ゲーム v(S)=1 if |S|>=2 では全員対称、効率性 Σ=1 から φ=1/3 ずつ。
    v_maj(mask) = count_ones(mask) >= 2 ? 1 : 0
    phi_m = shapley_value(3, v_maj, perms)
    @test phi_m == [1//3, 1//3, 1//3]
    @test sum(phi_m) == v_maj(full)

    @printf("Shapley: additive phi=%s; voting[3,1,1] q4 phi=%s (pivotal 4/1/1 of 6); majority phi=%s; efficiency sum=v(N)\n",
            string(phi_add), string(phi_v), string(phi_m))
end
