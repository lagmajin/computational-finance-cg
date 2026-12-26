# julia --startup-file=no experiments/secretary_problem.jl
# Secretary (秘書) 問題 / 最適停止 exact core。
# n 人を順番に面接 (順位のみ、再オファーなし)。最初の r-1 人を不採用とし、その後で
# 最初に「不採用組の最高」を上回る候補を採用する閾値戦略。最良を選ぶ成功確率:
#   r>=2: P(r) = (r-1)/n * Σ_{j=r}^{n} 1/(j-1)   (最良が位置 j, j>=r かつ j-1 までの最良が
#   不採用組にある確率 (r-1)/(j-1))。r=1 なら P=1/n。大 n で r≈n/e, P≈1/e。
# 小 n は全順列 enumeration でも検証。optional_stopping_wald/SPRT/e-process (逐次検定・停止)、
# inverse_binomial (停止数)、monty/selection (情報と選択)、optimal_stopping_american と接続。
using Test, Printf

function all_perms(n)
    res = Vector{Vector{Int}}()
    function gen(avail, cur)
        if isempty(avail)
            push!(res, copy(cur))
            return
        end
        for idx in eachindex(avail)
            x = avail[idx]
            rest = deleteat!(copy(avail), idx)
            gen(rest, vcat(cur, x))
        end
    end
    gen(collect(1:n), Int[])
    return res
end

secretary_formula(n, r) = r == 1 ? 1//n : (r-1)//n * sum((1//(j-1)) for j in r:n; init=0)

function secretary_success(perm, r)
    n = length(perm)
    best_rej = r > 1 ? maximum(perm[1:r-1]) : 0
    for j in r:n
        if perm[j] > best_rej
            return perm[j] == n      # 最大値 n (最良) を最初の記録として選んだか
        end
    end
    return false
end

sim_prob(perms, r) = count(p -> secretary_success(p, r), perms) // length(perms)

@testset "Secretary problem: exact formula matches exhaustive permutation simulation" begin
    p3 = all_perms(3)
    p4 = all_perms(4)
    @test length(p3) == 6
    @test length(p4) == 24

    # n=3: r=2 が最適、P=1/2 (r=1 は 1/3)。全順列シミュレーションと一致。
    @test secretary_formula(3, 1) == 1//3
    @test secretary_formula(3, 2) == 1//2
    @test sim_prob(p3, 2) == 1//2
    @test sim_prob(p3, 1) == 1//3

    # n=4: r=2 が最適で P=11/24。r=3 は 5/12。シミュレーションも一致。
    @test secretary_formula(4, 2) == 11//24
    @test secretary_formula(4, 3) == 5//12
    @test sim_prob(p4, 2) == 11//24
    @test sim_prob(p4, 3) == 5//12

    # n=4 で r=1..4 の formula 最大は r=2。
    vals = [secretary_formula(4, r) for r in 1:4]
    @test vals[2] == maximum(vals)

    @printf("Secretary: n=3 optimal r=2 P=%s (sim %s); n=4 r=2 P=%s (sim %s), r=3=%s; asymptotic r~n/e, P~1/e\n",
            string(secretary_formula(3,2)), string(sim_prob(p3,2)),
            string(secretary_formula(4,2)), string(sim_prob(p4,2)),
            string(secretary_formula(4,3)))
end
