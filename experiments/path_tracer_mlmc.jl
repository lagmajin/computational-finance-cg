# 箱型シーンのパストレーサに MLMC を適用する実験
#
#   julia --project=. experiments/path_tracer_mlmc.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    rng = Xoshiro(42)
    L = 80
    eps = 1e-3
    pilot = 2000

    # 参照値: 高サンプル数の単一レベル MC
    Lref = 150
    nref = 100_000
    s = 0.0
    s2 = 0.0
    for _ in 1:nref
        v = plain_sample(scene, rng, Lref)
        s += v
        s2 += v * v
    end
    ref = s / nref
    ref_se = sqrt(max(s2 / nref - ref^2, 0.0) / nref)
    @printf("参照値 (L=%d, n=%d): %.6f ± %.2e\n\n", Lref, nref, ref, ref_se)

    f = l -> delta_sample(scene, rng, l)
    t0 = time()
    res = mlmc_run(f, L; eps = eps, pilot = pilot)
    @printf("MLMC: ε = %.0e, L = %d, 総コスト = %.3e (%.1f s)\n", eps, L, res.cost,
            time() - t0)
    @printf("  推定値 = %.6f, RMSE = %.2e, 参照値との差 = %.2e\n", res.estimate,
            res.rmse, abs(res.estimate - ref))

    @printf("\n%3s %12s %8s %14s\n", "l", "V_l", "C_l", "M_l")
    for l in 0:L
        (l <= 10 || l % 10 == 0) &&
            @printf("%3d %12.4e %8.0f %14d\n", l, res.V[l + 1], res.C[l + 1],
                    res.M[l + 1])
    end

    # 同じ総コストでの素朴な MC
    pilot_plain = 5000
    s = 0.0
    s2 = 0.0
    for _ in 1:pilot_plain
        v = plain_sample(scene, rng, L)
        s += v
        s2 += v * v
    end
    m = s / pilot_plain
    var_plain = (s2 / pilot_plain - m * m) * pilot_plain / (pilot_plain - 1)
    n_plain = res.cost / (L + 1)
    @printf("\n素朴な MC (同コスト): サンプル数 = %.3e, 分散 = %.3e → RMSE = %.2e\n",
            n_plain, var_plain, sqrt(var_plain / n_plain))
end

main()
