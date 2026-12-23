# MLMC: 深いバウンスでの IS が高 albedo でも得になるか
#
# 3 手法を同一パイロット方式 (結合, 20,000 本, ε = 1e-3) で比較:
#   素朴        : コサインサンプリングのみ
#   IS (浅)     : 最初のバウンスだけ混合 IS
#   IS (深)     : 全バウンスで開口狙いの混合 IS
#
#   julia --project=. experiments/mlmc_sweep.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    L = 40
    eps = 1e-3
    @printf("%7s %6s %12s %12s %12s %8s %8s %10s %10s\n", "albedo", "hole",
            "コスト素朴", "コスト浅IS", "コスト深IS", "比浅", "比深", "推定素朴",
            "推定深IS")
    for albedo in (0.5, 0.7, 0.9), hole in (0.12, 0.24)
        scene = GlassScene(; albedo = albedo, hole_radius = hole)
        prop = caustic_proposal(scene; nth = 64, nph = 128)
        mixed = MixedAim(prop, 0.99)

        naive = mlmc_run_coupled(scene, :hole, 0.0, L; eps = eps, pilot = 20_000,
                                 rng = Xoshiro(3))
        shallow = mlmc_run_coupled(scene, mixed, 0.5, L; eps = eps, pilot = 20_000,
                                   rng = Xoshiro(3))
        deep = mlmc_run_coupled(scene, mixed, 0.5, L; eps = eps, pilot = 20_000,
                                rng = Xoshiro(3), deep = true)
        @printf("%7.1f %6.2f %12.3e %12.3e %12.3e %8.2f %8.2f %10.5f %10.5f\n",
                albedo, hole, naive.cost, shallow.cost, deep.cost,
                shallow.cost / naive.cost, deep.cost / naive.cost,
                naive.estimate, deep.estimate)
    end
end

main()
