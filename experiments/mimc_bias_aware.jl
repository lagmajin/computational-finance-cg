# バイアスを考慮した疎な MIMC インデックス集合の選択
#
# 同一パスを共有して P と全 Δ_i を評価し、尾
#   B = E[P] - Σ_{i∈I} E[Δ_i]
# を低分散に集約推定する。|尾の平均| ≤ max(θ ε, 2 se) まで集合を成長させ、
# 得られた集合上で最適割当の MIMC を行う。
#
#   julia --project=. experiments/mimc_bias_aware.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 40
    L2 = 5
    eps = 2e-2

    # 構造チェック: 1 パス内で Σ Δ = P が厳密に成り立つ
    rng = Xoshiro(1)
    err = 0.0
    for _ in 1:100
        P, D = coupled_path_values(scene, rng, L1, L2)
        err = max(err, abs(P - sum(D)))
    end
    @printf("構造チェック: max abs(P - sumD) = %.2e\n\n", err)

    # 参照値: E[P_{L1,L2}] の単一レベル MC
    rng_ref = Xoshiro(21)
    n = 20_000
    s = 0.0
    s2 = 0.0
    for _ in 1:n
        v = plain_nee_sample(scene, rng_ref, L1, L2)
        s += v
        s2 += v * v
    end
    ref = s / n
    ref_se = sqrt(max(s2 / n - ref^2, 0.0) / n)
    @printf("参照値 E[P_{%d,%d}]: %.4f ± %.2e\n\n", L1, L2, ref, ref_se)

    # 尾の集約推定で集合を成長
    rng2 = Xoshiro(3)
    t0 = time()
    g = mimc_grow(scene, rng2, L1, L2; eps = eps, n = 500, theta = 0.5)
    @printf("成長集合: %d index, 尾の平均 = %.3e ± %.3e (θ ε = %.1e) (%.1f s)\n",
            sum(g.keep), g.tail_mean, g.tail_se, 0.5 * eps, time() - t0)

    # 集合上で割り当てと推定
    rng3 = Xoshiro(4)
    res = mimc_fixed_set((l1, l2) -> mimc_delta(scene, rng3, l1, l2), g.keep;
                         eps = eps, pilot = 200)
    @printf("疎な集合: 推定値 = %.4f (誤差 %.2e), RMSE = %.2e, コスト = %.3e, S = %.3f\n",
            res.estimate, abs(res.estimate - ref), res.rmse, res.cost, res.S)

    # 全矩形との比較
    rng4 = Xoshiro(1)
    full = mimc_run((l1, l2) -> mimc_delta(scene, rng4, l1, l2), L1, L2; eps = eps,
                    pilot = 200)
    @printf("全矩形  : 推定値 = %.4f (誤差 %.2e), RMSE = %.2e, コスト = %.3e\n",
            full.estimate, abs(full.estimate - ref), full.rmse, full.cost)
    @printf("コスト比 (疎/全矩形) = %.2f\n", res.cost / full.cost)

    # 認証モード: 尾の標準誤差も ε/4 以下になるまで成長
    rng5 = Xoshiro(5)
    t0 = time()
    g2 = mimc_grow(scene, rng5, L1, L2; eps = eps, n = 2000, theta = 0.5,
                   se_max = eps / 4)
    @printf("\n認証成長: %d index, 尾の平均 = %.3e ± %.3e, se_max = %.1e (%.1f s)\n",
            sum(g2.keep), g2.tail_mean, g2.tail_se, eps / 4, time() - t0)

    rng6 = Xoshiro(6)
    res2 = mimc_fixed_set((l1, l2) -> mimc_delta(scene, rng6, l1, l2), g2.keep;
                          eps = eps, pilot = 200)
    @printf("認証疎集合: 推定値 = %.4f (誤差 %.2e), RMSE = %.2e, コスト = %.3e\n",
            res2.estimate, abs(res2.estimate - ref), res2.rmse, res2.cost)
    @printf("コスト比 (認証/全矩形) = %.2f\n", res2.cost / full.cost)

    # 集合の境界 (l1 ごとの最大 l2)
    n1, n2 = size(g.keep)
    shape = [maximum([l2 - 1 for l2 in 1:n2 if g.keep[l1, l2]]; init = -1) for l1 in 1:n1]
    @printf("境界 (l1: 最大 l2): ")
    for l1 in (0, 5, 10, 20, 30, 40)
        @printf("(%d: %d) ", l1, shape[l1 + 1])
    end
    @printf("\n")
end

main()
