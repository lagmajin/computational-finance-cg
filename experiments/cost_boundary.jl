# 境界拡張のコスト影響: L2max ごとのコスト代理 S²
#
# 共有サンプラーで両窓 (0.1, 0.5) / (0.1, 1.0) の V_i を推定し、
# 部分矩形 [0..40] × [0..l2max] の S² = (Σ √(V_i C_i))² を比較する。
#
#   julia --project=. experiments/cost_boundary.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 40
    L2 = 8
    n = 20_000
    C = [(l1 + 1) * (1 << l2) for l1 in 0:L1, l2 in 0:L2]

    @printf("%8s %14s %14s %10s\n", "L2max", "S² (0.1,0.5)", "S² (0.1,1.0)", "比")
    results = Dict{Float64, Vector{Float64}}()
    for (name, hi) in (("(0.1,0.5)", 0.5), ("(0.1,1.0)", 1.0))
        rng = Xoshiro(4)
        S1 = zeros(L1 + 1, L2 + 1)
        S2 = zeros(L1 + 1, L2 + 1)
        for _ in 1:n
            mv = mimc_path_values(scene, rng, L1, L2; lo = 0.10, hi = hi)
            S1 .+= mv
            S2 .+= mv .^ 2
        end
        V = max.((S2 ./ n .- (S1 ./ n) .^ 2) .* n ./ (n - 1), 0.0)
        results[hi] = Float64[]
        for l2max in (4, 5, 6, 7)
            sig = sum(sqrt.(V[1:L1 + 1, 1:l2max + 1] .* C[1:L1 + 1, 1:l2max + 1]))
            push!(results[hi], sig^2)
        end
    end
    for (k, l2max) in enumerate((4, 5, 6, 7))
        a = results[0.5][k]
        b = results[1.0][k]
        @printf("%8d %14.1f %14.1f %10.2f\n", l2max, a, b, a / b)
    end
end

main()
