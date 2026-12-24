# julia --startup-file=no experiments/neyman_mlmc_allocation.jl
# MLMC/Neyman 最適配分: 予算 B のもと sum V_l/n_l を最小化する連続解。
# n_l ∝ sqrt(V_l/C_l), 最小分散 = (sum sqrt(V_l C_l))^2 / B。
# パイロット分散 V_l=0 (ゼロヒット) では式が n_l=0 を返すため、下限/CP 上限が要る
# (tail_risk_floor.jl, mlmc_zero_policy_sweep, 高 albedo 外れ値 0.725)。
using Test, Printf

neyman_n(V, C, B) = B .* sqrt.(V ./ C) ./ sum(sqrt.(V .* C))
var_sum(V, n) = sum(V[k]/n[k] for k in eachindex(V))
cost_sum(C, n) = sum(C[k]*n[k] for k in eachindex(C))

@testset "Neyman/MLMC optimal allocation under a fixed budget" begin
    V = (1, 1)
    C = (1, 4)
    B = 60

    s = sqrt.(V .* C)
    @test s == (1, 2)
    @test sum(s) == 3

    n = neyman_n(V, C, B)
    @test n == (20, 10)                       # n1:n2 = sqrt(1/1):sqrt(1/4) = 2:1
    @test cost_sum(C, n) == B
    min_var = var_sum(V, n)
    @test min_var == 3//20                    # 9/60 = 0.15
    @test min_var == sum(s)^2 / B

    # 同じ予算 n1+4 n2=60 上の実行可能な代替配分はすべて分散が大きい。
    equal_cost = (B/(2*C[1]), B/(2*C[2]))     # (30, 15/2), 各レベルに B/2 ずつ
    toward_L2 = (12, 12)
    toward_L1 = (40, 5)
    for x in (equal_cost, toward_L2, toward_L1)
        @test cost_sum(C, x) == B
        @test var_sum(V, x) > min_var
    end
    @test var_sum(V, equal_cost) == 1//6      # 0.1667 > 0.15
    @test var_sum(V, toward_L1) == 9//40     # 0.225

    # ゼロヒット・パイロット V2=0: 連続 Neyman 解は L2 に 0 本を割り当てる。
    Vz = (1, 0)
    nz = neyman_n(Vz, C, B)
    @test nz[2] == 0
    @test cost_sum(C, nz) == B
    # 真の V2>0 なら不適切。n>=1 の下限または CP 片側上限で安全側に振る必要がある。

    @printf("V=(1,1) C=(1,4) B=%d: optimal n=(%d,%d), min Var=%s; zero-hit starves L2 -> floor/CP\n",
            B, n[1], n[2], string(min_var))
end
