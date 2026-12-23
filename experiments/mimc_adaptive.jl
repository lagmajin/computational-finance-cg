# 適応的な MIMC インデックス集合 vs 全矩形
#
# 境界の平均 |E[Δ_i]| ≥ θ ε の間だけ集合を成長させる (バイアス制御)。
# 分散だけの利益基準で刈り込むと推定値が崩れることは mimc_adaptive の
# ドキュメントと研究ノートに記録している。
#
#   julia --project=. experiments/mimc_adaptive.jl

using ComputationalFinanceCG
using Random
using Printf

function boundary_shape(keep)
    n1, n2 = size(keep)
    return [maximum([l2 - 1 for l2 in 1:n2 if keep[l1, l2]]; init = -1) for l1 in 1:n1]
end

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 40
    L2 = 8
    eps = 2e-2
    pilot = 200

    # 参照値: E[P_{L1,L2}] の単一レベル MC
    rng = Xoshiro(21)
    n = 20_000
    s = 0.0
    s2 = 0.0
    for _ in 1:n
        v = plain_nee_sample(scene, rng, L1, L2)
        s += v
        s2 += v * v
    end
    ref = s / n
    ref_se = sqrt(max(s2 / n - ref^2, 0.0) / n)
    @printf("参照値 E[P_{%d,%d}]: %.4f ± %.2e\n\n", L1, L2, ref, ref_se)

    rng1 = Xoshiro(1)
    t0 = time()
    full = mimc_run((l1, l2) -> mimc_delta(scene, rng1, l1, l2), L1, L2; eps = eps,
                    pilot = pilot)
    @printf("全矩形       : 推定値 = %.4f (誤差 %.2e), RMSE = %.2e, コスト = %.3e, インデックス数 = %d (%.1f s)\n",
            full.estimate, abs(full.estimate - ref), full.rmse, full.cost,
            (L1 + 1) * (L2 + 1), time() - t0)

    rng2 = Xoshiro(2)
    t0 = time()
    ad = mimc_adaptive((l1, l2) -> mimc_delta(scene, rng2, l1, l2), L1, L2; eps = eps,
                       pilot = pilot, theta = 0.1)
    @printf("適応疎集合   : 推定値 = %.4f (誤差 %.2e), RMSE = %.2e, コスト = %.3e, インデックス数 = %d (%.1f s)\n",
            ad.estimate, abs(ad.estimate - ref), ad.rmse, ad.cost, sum(ad.keep),
            time() - t0)
    @printf("  θ ε = %.1e (バイアス許容), S = %.3f\n", 0.1 * eps, ad.S)
    @printf("  コスト削減率 = %.1f%%\n\n", 100 * (1 - ad.cost / full.cost))

    shape = boundary_shape(ad.keep)
    @printf("適応集合の境界 (l1: 最大 l2): ")
    for l1 in (0, 5, 10, 20, 30, 40)
        @printf("(%d: %d) ", l1, shape[l1 + 1])
    end
    @printf("\n")
end

main()
