# MLMC: 開口IS が素朴より低コストになる条件の掃引
#
# ε (目標精度), albedo, 開口半径を変えて、
#   素朴 (alpha = 0) vs 開口+コースティクス混合 IS (alpha = 0.5)
# の MLMC 総コストを同一パイロット方式 (結合, 20,000 本) で比較する。
#
#   julia --project=. experiments/mlmc_sweep.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    L = 40
    @printf("%8s %7s %6s %12s %12s %8s %10s %10s\n", "eps", "albedo", "hole",
            "コスト素朴", "コストIS", "比", "推定素朴", "推定IS")
    for eps in (1e-3, 3e-4), albedo in (0.5, 0.7, 0.9), hole in (0.06, 0.12, 0.24)
        scene = GlassScene(; albedo = albedo, hole_radius = hole)
        prop = caustic_proposal(scene; nth = 64, nph = 128)
        mixed = MixedAim(prop, 0.99)

        naive = mlmc_run_coupled(scene, :hole, 0.0, L; eps = eps, pilot = 20_000,
                                 rng = Xoshiro(3))
        withis = mlmc_run_coupled(scene, mixed, 0.5, L; eps = eps, pilot = 20_000,
                                  rng = Xoshiro(3))
        @printf("%8.0e %7.1f %6.2f %12.3e %12.3e %8.2f %10.5f %10.5f\n", eps,
                albedo, hole, naive.cost, withis.cost, withis.cost / naive.cost,
                naive.estimate, withis.estimate)
    end
end

main()
