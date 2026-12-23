# NEE の角度サンプリング改善: 一様半球層化 vs 開口の立体角狙い
#
# 境界 (40,7) のコスト代理 S² をガラス球シーンで比較する。
#
#   julia --project=. experiments/glass_nee_cost.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = GlassScene()
    L1 = 40
    L2 = 0
    n = 100_000
    C = [(l1 + 1) * (1 << l2) for l1 in 0:L1, l2 in 0:L2]
    for (name, nh) in (("半球層化", false), ("開口狙い", true))
        rng = Xoshiro(4)
        S1 = zeros(L1 + 1, L2 + 1)
        S2 = zeros(L1 + 1, L2 + 1)
        for _ in 1:n
            mv = glass_mimc_path_values(scene, rng, L1, L2; lo = 0.10, hi = 0.50,
                                        nee_hole = nh)
            S1 .+= mv
            S2 .+= mv .^ 2
        end
        V = max.((S2 ./ n .- (S1 ./ n) .^ 2) .* n ./ (n - 1), 0.0)
        sig = sum(sqrt.(V[1:L1 + 1, 1:L2 + 1] .* C[1:L1 + 1, 1:L2 + 1]))
        @printf("%-8s S²(境界 40,0) = %10.1f\n", name, sig^2)
    end
end

main()
