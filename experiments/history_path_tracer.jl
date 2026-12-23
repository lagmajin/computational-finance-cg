# 履歴の重み β の最適化 (Issue #3, ガラス球パストレーサ)
#
# 推定 = (1-β)·現在 + β·補正済み履歴。β を掃引して MSE とバイアスを測る。
# 「調光」= 開口サイズ 0.10 → 0.16。
#
#   julia --project=. experiments/history_path_tracer.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene_old = GlassScene(; hole_radius = 0.10)
    scene_new = GlassScene(; hole_radius = 0.16)
    L = 15
    npilot = 50_000
    rng = Xoshiro(4)

    mo = zeros(L + 1)
    mn = zeros(L + 1)
    for _ in 1:npilot
        mo .+= glass_path_values(scene_old, rng, :hole, 0.0, L)
        mn .+= glass_path_values(scene_new, rng, :hole, 0.0, L)
    end
    mo ./= npilot
    mn ./= npilot
    g = [mo[b + 1] != 0 ? mn[b + 1] / mo[b + 1] : 1.0 for b in 0:L]
    gbar = sum(mn) / sum(mo)
    target = sum(mn)
    @printf("target = %.5f, ḡ = %.3f\n\n", target, gbar)

    n = 20_000
    HS = zeros(n)
    HC = zeros(n)
    KP = zeros(n)
    for i in 1:n
        h1 = glass_path_values(scene_old, rng, :hole, 0.0, L)
        h2 = glass_path_values(scene_old, rng, :hole, 0.0, L)
        k1 = sum(glass_path_values(scene_new, rng, :hole, 0.0, L))
        k2 = sum(glass_path_values(scene_new, rng, :hole, 0.0, L))
        H = (h1 .+ h2) ./ 2
        HS[i] = sum(H)
        HC[i] = sum(H[b + 1] * g[b + 1] for b in 0:L)
        KP[i] = (k1 + k2) / 2
    end

    @printf("%6s %12s %12s %12s %12s %12s\n", "β", "補正なし MSE",
            "一括 MSE", "成分別 MSE", "一括 バイアス", "一括 分散")
    for beta in (0.0, 0.1, 0.25, 0.5, 0.75)
        m_naive = mean(((1 - beta) .* KP .+ beta .* HS .- target) .^ 2)
        e_bulk = (1 - beta) .* KP .+ beta .* gbar .* HS
        m_bulk = mean((e_bulk .- target) .^ 2)
        m_comp = mean(((1 - beta) .* KP .+ beta .* HC .- target) .^ 2)
        @printf("%6.2f %12.3e %12.3e %12.3e %12.3e %12.3e\n", beta, m_naive,
                m_bulk, m_comp, mean(e_bulk) - target, var(e_bulk))
    end
end

main()
