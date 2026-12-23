# 箱型シーンでの MIMC (Multi-Index Monte Carlo) 実験
#
# 2 軸: バウンス深度 l1 × 環境光 NEE の角度層別 2^l2
#
#   julia --project=. experiments/mimc_box.jl

using ComputationalFinanceCG
using Random
using Printf

function run_config(; L1, L2, eps, pilot, seed, albedo = 0.9)
    scene = BoxScene(albedo = albedo, env = 1.0)
    rng = Xoshiro(seed)

    t0 = time()
    res = mimc_run((l1, l2) -> mimc_delta(scene, rng, l1, l2), L1, L2;
                   eps = eps, pilot = pilot)
    elapsed = time() - t0

    # 同コストの素朴な MC (最上位レベル固定)
    cost_per_sample = (L1 + 1) * (1 << L2)
    n_plain = max(1, floor(Int, res.cost / cost_per_sample))
    _, pv = level_stats(() -> plain_nee_sample(scene, rng, L1, L2), 2000)
    plain_rmse = sqrt(pv / n_plain)

    @printf("L1 = %d, L2 = %d, ε = %.0e, pilot = %d (%.1f s)\n", L1, L2, eps,
            pilot, elapsed)
    @printf("  MIMC: 推定値 = %.4f, RMSE = %.2e, 総コスト = %.3e\n",
            res.estimate, res.rmse, res.cost)
    @printf("  素朴な MC: サンプル数 = %d, 分散 = %.3e → RMSE = %.2e\n",
            n_plain, pv, plain_rmse)
    @printf("  V_{l1,0}: ")
    for l1 in 0:min(L1, 6)
        @printf("%.2e ", res.V[l1 + 1, 1])
    end
    @printf("\n  V_{0,l2}: ")
    for l2 in 0:L2
        @printf("%.2e ", res.V[1, l2 + 1])
    end
    @printf("\n\n")
    return res
end

function main()
    run_config(; L1 = 40, L2 = 5, eps = 2e-2, pilot = 200, seed = 1)
    run_config(; L1 = 40, L2 = 8, eps = 2e-2, pilot = 200, seed = 2)
    scene = BoxScene(albedo = 0.9, env = 1.0)
    window_comparison(scene, Xoshiro(3))
    allocation_comparison(scene, Xoshiro(4))
end

# 窓付きの実測 (V_i, C_i) を最適割当に組み込み、窓なしと総コストを比較する
function allocation_comparison(scene, rng)
    L1 = 40
    L2 = 5
    eps = 2e-2
    pilot = 200
    r0 = mimc_run((l1, l2) -> mimc_delta(scene, rng, l1, l2), L1, L2; eps = eps,
                  pilot = pilot)
    r1 = mimc_run_windowed(scene, rng, L1, L2; eps = eps, pilot = pilot)
    r2 = mimc_run_windowed(scene, rng, L1, L2; eps = eps, pilot = pilot, scale = true)
    @printf("\n割当コストの比較 (L1=%d, L2=%d, ε=%.0e, pilot=%d):\n", L1, L2, eps,
            pilot)
    @printf("  窓なし      : 推定 %.4f, RMSE %.2e, コスト %.3e\n", r0.estimate,
            r0.rmse, r0.cost)
    @printf("  窓(固定)    : 推定 %.4f, RMSE %.2e, コスト %.3e, S = %.2f\n",
            r1.estimate, r1.rmse, r1.cost, r1.S)
    @printf("  窓(スケール): 推定 %.4f, RMSE %.2e, コスト %.3e, S = %.2f\n",
            r2.estimate, r2.rmse, r2.cost, r2.S)
    @printf("  コスト比 (固定/なし) = %.2f, (スケール/なし) = %.2f\n",
            r1.cost / r0.cost, r2.cost / r0.cost)
end

function stats2(f, n)
    s = 0.0
    s2 = 0.0
    c = 0.0
    for _ in 1:n
        v, cost = f()
        s += v
        s2 += v * v
        c += cost
    end
    m = s / n
    v = (s2 / n - m * m) * n / (n - 1)
    return (mean = m, var = v, cost = c / n)
end

# インデックスごとの窓: 固定窓 vs albedo スケール窓 (実測コスト)
function window_comparison(scene, rng)
    @printf("インデックスごとの窓 (n = 10,000):\n")
    @printf("%4s %4s %10s %10s %10s %8s %10s %8s\n", "l1", "l2", "平均", "素朴 V",
            "窓 V", "効率(窓)", "スケール V", "効率(スケール)")
    for l1 in (2, 5, 8), l2 in (0, 4)
        n = 10_000
        r0 = stats2(() -> (mimc_delta(scene, rng, l1, l2), l1 + 1), n)
        r1 = stats2(() -> mimc_delta_window(scene, rng, l1, l2), n)
        r2 = stats2(() -> mimc_delta_window(scene, rng, l1, l2; scale = true), n)
        @printf("%4d %4d %10.5f %10.3e %10.3e %8.2f %10.3e %8.2f\n", l1, l2,
                r0.mean, r0.var, r1.var, (r0.var * r0.cost) / (r1.var * r1.cost),
                r2.var, (r0.var * r0.cost) / (r2.var * r2.cost))
    end
end

main()
