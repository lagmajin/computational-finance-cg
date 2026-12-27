# julia --startup-file=no experiments/sobol_sensitivity_bridge.jl
# FE->CG/UQ 橋渡し: Sobol グローバル感度指数 (第1次 S_i と全効果 S_Ti) の exact core。
#
# 独立入力 Xi のモデル Y=f(X)。Hoeffding/Sobol 分解 f=f0+Σ f_i+Σ f_ij+... の直交成分分散
# D=Var(Y)=Σ D_i+Σ D_ij+... に対し、
#   第1次指数   S_i  = Var(E[Y|Xi]) / D                         (Xi 単独の主効果)
#   全効果指数  S_Ti = E[Var(Y|X_-i)] / D = 1-Var(E[Y|X_-i])/D  (Xi を含む全成分; 相互作用込み)
# d=2 では D_Ti = D_i + D_ij, S_Ti = S_i + S_ij。加法モデル (相互作用なし) では S_Ti=S_i,
# Σ S_i=1。相互作用があると S_Ti>S_i で、第1次指数の和は 1 未満、残りが相互作用成分。
# Saltelli 等の pick-freeze MC 推定はこの条件付き平均/分散をサンプルで推定する。ここは小さな離散
# 積空間を全列挙 (母集団/oracle) し、グループ化による条件付きモーメントで exact に計算する。
#
# exact toy: 独立 Rademacher X1,X2∈{-1,+1} 各 1/4, f=a X1+b X2+c X1 X2 (a=1,b=2,c=2)。
# 3 項は直交 (平均0・相互共分散0) で D=a²+b²+c²=9。E[f|X1]=aX1 -> D1=a²=1, D2=b²=4。
# 全効果は他方で固定して Xi を動かす条件付き残差分散: D_T1=a²+c²=5, D_T2=b²+c²=8。
using Test, Printf

# 全積空間 rows = (x1,x2,y) を構築 (Rademacher 2入力, 各組 1/4)。
function build_rows(a, b, c)
    rows = Tuple{Int,Int,Int}[]
    for x1 in (-1, 1), x2 in (-1, 1)
        push!(rows, (x1, x2, a*x1 + b*x2 + c*x1*x2))
    end
    return rows
end

# E[Y | X_k=v] を v ごとに求め、その分散 Var(E[Y|Xk]) を返す (各 Xi 値は等確率)。
function first_order_partial(rows, k)
    g = Dict{Int, Vector{Int}}()
    for r in rows
        key = k == 1 ? r[1] : r[2]
        push!(get!(g, key, Int[]), r[3])
    end
    ks = sort(collect(keys(g)))
    means = [sum(g[key]) // length(g[key]) for key in ks]
    grand = sum(means) // length(means)          # E_Xi E[Y|Xi] = E[Y]
    return sum((m - grand)^2 for m in means) // length(means)
end

within_var(v) = (m = sum(v) // length(v); sum((y - m)^2 for y in v) // length(v))

# 全効果部分分散 E[Var(Y | X_-k)]: 補集合 X_-k (d=2 では他方 Xj) でグループ化し、
# 各グループ内で Xk を動かした条件付き分散を、補集合の周辺確率 (等確率) で平均する。
function total_effect_partial(rows, k)
    j = k == 1 ? 2 : 1                            # X_-k = 他方の入力
    g = Dict{Int, Vector{Int}}()
    for r in rows
        key = j == 1 ? r[1] : r[2]                # 補集合 Xj の値でグループ化
        push!(get!(g, key, Int[]), r[3])          # グループ内では Xk が ±1 に変化
    end
    ks = sort(collect(keys(g)))
    return sum(within_var(g[key]) for key in ks) // length(ks)
end

total_variance(rows) = (ys = [r[3] for r in rows]; μ = sum(ys)//length(ys);
                        sum((y - μ)^2 for y in ys) // length(ys))
mean_y(rows) = sum(r[3] for r in rows) // length(rows)

@testset "Sobol sensitivity: first-order and total-effect indices on exact product space" begin
    # --- 相互作用あり f = X1 + 2 X2 + 2 X1 X2 ---
    rows = build_rows(1, 2, 2)
    @test length(rows) == 4
    @test mean_y(rows) == 0                       # 全項平均 0

    D  = total_variance(rows)
    D1 = first_order_partial(rows, 1)
    D2 = first_order_partial(rows, 2)
    DT1 = total_effect_partial(rows, 1)
    DT2 = total_effect_partial(rows, 2)

    @test D == 9                                  # a²+b²+c² = 1+4+4
    @test D1 == 1                                 # a²
    @test D2 == 4                                 # b²
    @test DT1 == 5                                # a²+c² (X1 を含む主+相互作用)
    @test DT2 == 8                                # b²+c²

    S1, S2 = D1/D, D2/D
    ST1, ST2 = DT1/D, DT2/D
    S12 = 1 - S1 - S2                             # d=2 の相互作用成分 S_12

    @test S1 == 1//9
    @test S2 == 4//9
    @test ST1 == 5//9
    @test ST2 == 8//9
    @test S12 == 4//9
    @test S1 + S2 + S12 == 1
    # 全効果 = 主効果 + その入力を含む相互作用 (d=2 では S_Ti = S_i + S_ij)。
    @test ST1 == S1 + S12
    @test ST2 == S2 + S12
    @test ST1 >= S1 && ST2 >= S2                  # 相互作用で全効果は主効果以上

    # --- 加法モデル c=0: f = X1 + 2 X2 (相互作用なし) では全効果=第1次、Σ S_i=1 ---
    rows0 = build_rows(1, 2, 0)
    D0  = total_variance(rows0)
    d1 = first_order_partial(rows0, 1)
    d2 = first_order_partial(rows0, 2)
    t1 = total_effect_partial(rows0, 1)
    t2 = total_effect_partial(rows0, 2)
    @test D0 == 5                                 # 1+4
    @test d1 == 1 && d2 == 4
    @test t1 == d1 && t2 == d2                    # 相互作用なし: E[Var(Y|X_-i)] = Var(E[Y|Xi])
    @test t1/D0 == d1/D0 == 1//5
    @test t2/D0 == d2/D0 == 4//5
    @test d1/D0 + d2/D0 == 1                      # 第1次指数の和が 1 (残差相互作用 0)

    @printf("Sobol bridge interaction f=X1+2X2+2X1X2: D=%s S1=%s S2=%s ST1=%s ST2=%s S12=%s; additive c=0: STi=Si, sum Si=1\n",
            string(D), string(S1), string(S2), string(ST1), string(ST2), string(S12))
end
