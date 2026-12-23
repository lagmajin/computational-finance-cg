# 分散推定の安定化: 周辺標本分散 vs median-of-means (MoM)
#
# 窓変種 (固定 vs hi スケール) を複数シードで評価し、
# 推定値のシード間のばらつきを比較する。
#
#   julia --project=. experiments/variance_robustness.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = GlassScene(; albedo = 0.9)
    l = 8
    n = 100_000
    highs = [1.0 * 0.9^b for b in 0:(l - 1)]
    variants = [
        ("固定      ", r -> glass_delta_window(scene, r, :hole, 0.5, l)),
        ("hi スケール", r -> glass_delta_window(scene, r, :hole, 0.5, l; hi = highs)),
    ]
    for (name, f) in variants
        @printf("%s\n", name)
        for seed in (1, 2, 3)
            rng = Xoshiro(seed)
            vals = Vector{Float64}(undef, n)
            for i in 1:n
                vals[i], _ = f(rng)
            end
            vmarg = var(vals)
            vmo, se = mom_variance(vals)
            @printf("  seed %d  周辺 %.3e   MoM %.3e ± %.2e\n", seed, vmarg, vmo, se)
        end
    end
end

main()
