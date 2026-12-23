# 重み窓を結合パイロット MLMC パイプラインで再検証
#
# albedo 0.9, L = 20, ε = 1e-3, パイロット 20,000 本 (全手法で同一方式)。
# コストは Σ M_l C_l (窓付きは実測セグメント数の累積平均)。
#
#   julia --project=. experiments/mlmc_window.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = GlassScene(; albedo = 0.9)
    prop = caustic_proposal(scene; nth = 64, nph = 128)
    mixed = MixedAim(prop, 0.99)
    L = 20
    eps = 1e-3

    highs20 = [1.0 * 0.9^b for b in 0:L]
    runs = [
        ("素朴", () -> mlmc_run_coupled(scene, :hole, 0.0, L; eps = eps,
                                       pilot = 20_000, rng = Xoshiro(3))),
        ("浅IS", () -> mlmc_run_coupled(scene, mixed, 0.5, L; eps = eps,
                                       pilot = 20_000, rng = Xoshiro(3))),
        ("窓(開口)", () -> mlmc_run_coupled(scene, :hole, 0.5, L; eps = eps,
                                           pilot = 20_000, rng = Xoshiro(3),
                                           window = (0.10, 1.0))),
        ("窓(混合)", () -> mlmc_run_coupled(scene, mixed, 0.5, L; eps = eps,
                                           pilot = 20_000, rng = Xoshiro(3),
                                           window = (0.10, 1.0))),
        ("窓(混,hiS)", () -> mlmc_run_coupled(scene, mixed, 0.5, L; eps = eps,
                                             pilot = 20_000, rng = Xoshiro(3),
                                             window = (0.10, highs20))),
    ]
    @printf("%-6s %10s %10s %12s %8s\n", "手法", "推定値", "RMSE", "コスト", "比")
    base = NaN
    for (name, f) in runs
        t0 = time()
        r = f()
        isnan(base) && (base = r.cost)
        @printf("%-6s %10.5f %10.2e %12.3e %8.2f (%.1f s)\n", name, r.estimate,
                r.rmse, r.cost, r.cost / base, time() - t0)
    end
end

main()
