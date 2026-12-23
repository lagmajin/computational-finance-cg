# MLMC × レアイベント IS + 結合パイロット分散推定
#
# パイロットの V_l を (a) レベルごとに独立サンプル (pilot = 2000) と
# (b) 同一パス共有で全レベルを評価 (pilot = 20000) で推定し、
# 名目 RMSE が参照値との実誤差と整合するか比較する。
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

    configs = [("素朴", :hole, 0.0), ("開口", :hole, 0.5), ("混合", mixed, 0.5)]
    @printf("%-6s %-4s %-32s %-24s %8s\n", "手法", "パイロット", "推定値 (seed 3/4/5)",
            "名目RMSE比 (seed 3/4/5)", "最大比")
    for (name, aim, alpha) in configs
        for (pname, coupled) in (("独立", false), ("結合", true))
            ests = Float64[]
            ratios = Float64[]
            for seed in (3, 4, 5)
                rng = Xoshiro(seed)
                res = coupled ?
                      mlmc_run_coupled(scene, aim, alpha, L; eps = eps,
                                       pilot = 20_000, rng = rng) :
                      mlmc_run(l -> glass_delta(scene, rng, aim, alpha, l), L;
                               eps = eps, pilot = 2000)
                push!(ests, res.estimate)
                push!(ratios, abs(res.estimate - ref) / res.rmse)
            end
            @printf("%-6s %-4s %-32s %-24s %8.1f\n", name, pname,
                    join(string.(round.(ests; digits = 5)), " "),
                    join(string.(round.(ratios; digits = 1)), " "),
                    maximum(ratios))
        end
    end
end

main()
