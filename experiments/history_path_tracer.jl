# 履歴の重み β の理論予測と再現確認 (Issue #3, ガラス球パストレーサ)
#
# 一括補正は任意の β で不偏: E = (1-β)μ_new + β ḡ μ_old = μ_new。
# MSE(β) = (1-β)² V_K + β² ḡ² V_H (H と K は独立) → β* = V_K/(V_K + ḡ² V_H)。
# 2 つの開口ペアで実測の argmin と比較する。
#
#   julia --project=. experiments/history_path_tracer.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function one_config(hole_old, hole_new, n, L, npilot, rng)
    scene_old = GlassScene(; hole_radius = hole_old)
    scene_new = GlassScene(; hole_radius = hole_new)

    mo = zeros(L + 1)
    mn = zeros(L + 1)
    for _ in 1:npilot
        mo .+= glass_path_values(scene_old, rng, :hole, 0.0, L)
        mn .+= glass_path_values(scene_new, rng, :hole, 0.0, L)
    end
    mo ./= npilot
    mn ./= npilot
    gbar = sum(mn) / sum(mo)
    target = sum(mn)

    HS = zeros(n)
    KP = zeros(n)
    for i in 1:n
        h1 = glass_path_values(scene_old, rng, :hole, 0.0, L)
        h2 = glass_path_values(scene_old, rng, :hole, 0.0, L)
        k1 = sum(glass_path_values(scene_new, rng, :hole, 0.0, L))
        k2 = sum(glass_path_values(scene_new, rng, :hole, 0.0, L))
        HS[i] = (sum(h1) + sum(h2)) / 2
        KP[i] = (k1 + k2) / 2
    end
    VH = var(HS)
    VK = var(KP)
    bstar = VK / (VK + gbar^2 * VH)

    @printf("開口 %.2f → %.2f (ḡ = %.3f, target = %.5f): 理論 β* = %.3f\n",
            hole_old, hole_new, gbar, target, bstar)
    @printf("%8s %12s\n", "β", "一括 MSE")
    best = (Inf, NaN)
    for beta in 0.0:0.05:0.75
        m = mean(((1 - beta) .* KP .+ beta .* gbar .* HS .- target) .^ 2)
        m < best[1] && (best = (m, beta))
        @printf("%8.2f %12.3e\n", beta, m)
    end
    @printf("  → 実測 argmin β = %.2f (MSE %.3e)\n\n", best[2], best[1])
end

function main()
    rng = Xoshiro(4)
    one_config(0.10, 0.16, 15_000, 15, 50_000, rng)
    one_config(0.12, 0.20, 15_000, 15, 50_000, rng)
end

main()
