# 窓付き MIMC をガラス球シーンへ適用
#
# 共有パスサンプラー (ガラス版) で両窓の V_i を推定し、コスト代理 S² を比較する。
#
#   julia --project=. experiments/glass_window_cost.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = GlassScene()
    L1 = 20
    L2 = 4
    n = 5_000
    C = [(l1 + 1) * (1 << l2) for l1 in 0:L1, l2 in 0:L2]

    results = Dict{Float64, Float64}()
    for (name, hi) in (("(0.1,0.5)", 0.5), ("(0.1,1.0)", 1.0))
        rng = Xoshiro(4)
        S1 = zeros(L1 + 1, L2 + 1)
        S2 = zeros(L1 + 1, L2 + 1)
        for _ in 1:n
            mv = glass_mimc_path_values(scene, rng, L1, L2; lo = 0.10, hi = hi)
            S1 .+= mv
            S2 .+= mv .^ 2
        end
        V = max.((S2 ./ n .- (S1 ./ n) .^ 2) .* n ./ (n - 1), 0.0)
        sig = sum(sqrt.(V .* C))
        results[hi] = sig^2
        @printf("%-10s n=%d  S² = %10.1f\n", name, n, sig^2)
    end
    @printf("比 (0.5 / 1.0) = %.2f\n", results[0.5] / results[1.0])
end

main()
