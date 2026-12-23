# Issue #3 のペア履歴補正をガラス球パストレーサで実証
#
# 「調光」= 開口サイズの変更 (旧 0.10 → 新 0.16)。
# 履歴 = 旧設定で取った 2 サンプルの平均、現在 = 新設定の 2 サンプルの平均。
# 一括補正 (平均ゲイン) / 成分別補正 (レベルごとのゲイン) / 履歴破棄を比較する。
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

    # パイロット: 各レベルの平均からゲイン g_b = E_new/E_old を推定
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
    @printf("target = %.5f, ḡ = %.3f\n", target, gbar)

    n = 20_000
    se = zeros(4) # naive, bulk, comp, disc
    for _ in 1:n
        h1 = glass_path_values(scene_old, rng, :hole, 0.0, L)
        h2 = glass_path_values(scene_old, rng, :hole, 0.0, L)
        k1 = sum(glass_path_values(scene_new, rng, :hole, 0.0, L))
        k2 = sum(glass_path_values(scene_new, rng, :hole, 0.0, L))
        H = (h1 .+ h2) ./ 2
        Kp = (k1 + k2) / 2
        hs = sum(H)
        hc = sum(H[b + 1] * g[b + 1] for b in 0:L)
        ests = ((hs + Kp) / 2, (gbar * hs + Kp) / 2, (hc + Kp) / 2, Kp)
        for (i, e) in enumerate(ests)
            se[i] += (e - target)^2
        end
    end
    mse = se ./ n
    @printf("MSE: naive = %.3e  bulk = %.3e  comp = %.3e  disc = %.3e\n",
            mse[1], mse[2], mse[3], mse[4])
    @printf("比 bulk : comp : disc = %.2f : %.2f : %.2f\n",
            mse[2] / mse[2], mse[3] / mse[2], mse[4] / mse[2])
end

main()
