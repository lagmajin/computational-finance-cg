# 最終形: 開口狙い NEE × 重み窓 × コースティクス混合提案
#
# 境界 (40,0)、窓 (0.1, 0.5) で S² を比較する。
#
#   julia --project=. experiments/glass_nee_cost.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = GlassScene()
    prop = caustic_proposal(scene; nth = 64, nph = 128)
    mixed = MixedAim(prop, 0.99)
    L1 = 40
    L2 = 0
    n = 100_000
    C = [(l1 + 1) * (1 << l2) for l1 in 0:L1, l2 in 0:L2]
    configs = [("半球", false, nothing), ("開口", true, nothing),
               ("開口+混合", true, mixed)]
    for (name, nh, aim) in configs
        rng = Xoshiro(4)
        S1 = zeros(L1 + 1, L2 + 1)
        S2 = zeros(L1 + 1, L2 + 1)
        for _ in 1:n
            mv = glass_mimc_path_values(scene, rng, L1, L2; lo = 0.10, hi = 0.50,
                                        nee_hole = nh, aim = aim)
            S1 .+= mv
            S2 .+= mv .^ 2
        end
        V = max.((S2 ./ n .- (S1 ./ n) .^ 2) .* n ./ (n - 1), 0.0)
        sig = sum(sqrt.(V .* C))
        @printf("%-10s S²(境界 40,0) = %10.3f\n", name, sig^2)
    end
end

main()
