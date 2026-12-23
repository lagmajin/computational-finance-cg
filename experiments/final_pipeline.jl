# 確定した境界 (L1=40, L2=7) と窓 (0.10, 0.50) でのエンドツーエンド確認
#
#   julia --project=. experiments/final_pipeline.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 40
    L2 = 7
    eps = 2e-2
    pilot = 50
    rng0 = Xoshiro(4)
    rng1 = Xoshiro(4)

    t0 = time()
    r0 = mimc_run((l1, l2) -> mimc_delta(scene, rng0, l1, l2), L1, L2; eps = eps,
                  pilot = pilot)
    t1 = time()
    r1 = mimc_run_windowed(scene, rng1, L1, L2; eps = eps, pilot = pilot, lo = 0.10,
                           hi = 0.50)
    t2 = time()

    @printf("境界 (L1, L2) = (%d, %d), ε = %.0e, pilot = %d\n", L1, L2, eps, pilot)
    @printf("%-8s %10s %10s %12s %8s\n", "手法", "推定値", "RMSE", "総コスト", "比")
    @printf("%-8s %10.4f %10.2e %12.3e %8.2f  (%.0f s)\n", "素朴", r0.estimate,
            r0.rmse, r0.cost, 1.0, t1 - t0)
    @printf("%-8s %10.4f %10.2e %12.3e %8.2f  (%.0f s)\n", "窓付き", r1.estimate,
            r1.rmse, r1.cost, r1.cost / r0.cost, t2 - t1)
end

main()
