# 反対称変数 (Antithetic Variates) の実験
#
# 同じ乱数列 us と鏡映パス -us の Δ_l を平均する。
# 1 サンプルあたり 2 パス分のコストなので、効率比 = Var(単一) / (2 Var(対称平均)) で比較する。
#
#   julia --project=. experiments/antithetic_box.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    rng = Xoshiro(5)
    n = 20_000
    @printf("%3s %12s %12s %10s\n", "l", "Var(Δ)", "Var(対称平均)", "効率比")
    for l in 0:2:30
        _, v1 = level_stats(() -> delta_sample(scene, rng, l), n)
        _, v2 = level_stats(() -> delta_sample_antithetic(scene, rng, l), n ÷ 2)
        eff = v1 / (2 * v2)
        @printf("%3d %12.4e %12.4e %10.2f\n", l, v1, v2, eff)
    end
end

main()
