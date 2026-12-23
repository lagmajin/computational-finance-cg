# MLMC とレアイベント重点サンプリングの組み合わせ
#
# ガラス球シーンで、バウンス深度をレベルとした MLMC を回す。
# 最初のバウンスに混合 IS (開口 + コースティクス) を入れた場合と素朴な場合で
# RMSE と総コストを比較する。
#
#   julia --project=. experiments/glass_mlmc.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = GlassScene()
    prop = caustic_proposal(scene; nth = 64, nph = 128)
    mixed = MixedAim(prop, 0.99)
    L = 40
    eps = 1e-3
    pilot = 2000

    # 参照値: 単一レベル MC で P_L を多数サンプル
    rng_ref = Xoshiro(11)
    nref = 100_000
    sr = 0.0
    sr2 = 0.0
    for _ in 1:nref
        v = 0.0
        for l in 0:L
            v += glass_delta(scene, rng_ref, :hole, 0.0, l)
        end
        sr += v
        sr2 += v * v
    end
    ref = sr / nref
    ref_se = sqrt(max(sr2 / nref - ref^2, 0.0) / nref)
    @printf("参照値 E[P_%d]: %.5f ± %.2e\n\n", L, ref, ref_se)

    configs = [("素朴", :hole, 0.0), ("開口 α=0.5", :hole, 0.5),
               ("混合 α=0.5", mixed, 0.5)]
    @printf("%-12s %10s %10s %12s %12s %12s %12s %12s\n", "手法", "推定値", "RMSE",
            "総コスト", "V_0", "V_2", "V_5", "V_8")
    for (name, aim, alpha) in configs
        rng = Xoshiro(3)
        t0 = time()
        res = mlmc_run(l -> glass_delta(scene, rng, aim, alpha, l), L; eps = eps,
                       pilot = pilot)
        @printf("%-12s %10.5f %10.2e %12.3e %12.3e %12.3e %12.3e %12.3e  (%.1f s)\n",
                name, res.estimate, res.rmse, res.cost, res.V[1], res.V[3],
                res.V[6], res.V[9], time() - t0)
        @printf("%-12s   参照値との差 = %.2e (名目 RMSE の %.1f 倍)\n", "",
                abs(res.estimate - ref), abs(res.estimate - ref) / res.rmse)
    end
end

main()
