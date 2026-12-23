# 窓パラメータ (lo, hi) と MIMC 割当の交互最適化
#
# 窓を固定 → 実測 (V_i, C_i) から最適割当とコスト 2ε⁻²S² を計算 → 窓を更新、
# を交互に繰り返す (ここでは窓の候補グリッドを各 1 回評価)。
#
#   julia --project=. experiments/mimc_joint_opt.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 20
    L2 = 4
    eps = 2e-2
    pilot = 200

    candidates = ((0.05, 0.5), (0.05, 1.0), (0.1, 0.5), (0.1, 1.0), (0.25, 2.0))
    @printf("%6s %6s %12s %12s %12s\n", "lo", "hi", "S", "割当コスト", "推定値")
    best = (Inf, 0.0, 0.0)
    for (lo, hi) in candidates
        rng = Xoshiro(4)
        res = mimc_run_windowed(scene, rng, L1, L2; eps = eps, pilot = pilot,
                                lo = lo, hi = hi)
        T = 2 / eps^2 * res.S^2
        @printf("%6.2f %6.2f %12.3f %12.3e %12.4f\n", lo, hi, res.S, T,
                res.estimate)
        if T < best[1]
            best = (T, lo, hi)
        end
    end
    @printf("\n最良: (lo, hi) = (%.2f, %.2f), 割当コスト = %.3e\n", best[2], best[3],
            best[1])

    crn_compare(scene, 20, 4, eps, pilot)
    crn_compare(scene, 40, 5, eps, pilot)
end

# CRN ペア比較: 同一シードで (0.10, 0.50) vs (0.10, 1.0)
function crn_compare(scene, L1, L2, eps, pilot)
    @printf("\nCRN ペア比較 (L1=%d, L2=%d):\n", L1, L2)
    diffs = Float64[]
    for seed in 1:5
        ra = mimc_run_windowed(scene, Xoshiro(seed), L1, L2; eps = eps,
                               pilot = pilot, lo = 0.10, hi = 0.50)
        rb = mimc_run_windowed(scene, Xoshiro(seed), L1, L2; eps = eps,
                               pilot = pilot, lo = 0.10, hi = 1.0)
        push!(diffs, ra.S - rb.S)
        @printf("  seed %d: S(0.1,0.5) = %.3f, S(0.1,1.0) = %.3f, 差 = %+.3f\n", seed,
                ra.S, rb.S, ra.S - rb.S)
    end
    md = sum(diffs) / length(diffs)
    sd = sqrt(sum((diffs .- md) .^ 2) / (length(diffs) - 1))
    se = sd / sqrt(length(diffs))
    @printf("  平均差 = %+.3f ± %.3f → %s\n", md, se,
            abs(md) > 2 * se ? "有意" : "有意でない")
end

main()
