# Conditional Monte Carlo とロシアンルーレット (最適打ち切り) の実験
#
#   julia --project=. experiments/conditional_rr.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    rng = Xoshiro(3)

    # --- 条件付きモンテカルロ: レベル 0 の脱出寄与は解析的に積分できる ---
    scene0 = GlassScene(; radius = 0.0, albedo = 0.9)
    n = 200_000
    m1, v1 = level_stats(() -> glass_delta(scene0, rng, :hole, 0.0, 0), n)
    m2, v2 = level_stats(() -> glass_delta_cmc(scene0, rng, 0), n)
    @printf("CMC (レベル 0): 素朴 = %.5f (分散 %.3e)  条件付き = %.5f (分散 %.3e)\n\n",
            m1, v1, m2, v2)

    # --- ロシアンルーレット: 分散 × コストで効率を比較 ---
    scene = BoxScene(albedo = 0.9, env = 1.0)
    l = 6
    m0, v0 = level_stats(() -> delta_sample(scene, rng, l), 200_000)
    c0 = l + 1
    @printf("l = %d  素朴: 平均 = %.5f, 分散 = %.3e, コスト = %d\n", l, m0, v0, c0)
    @printf("%8s %10s %12s %8s %9s\n", "q", "平均", "分散", "コスト", "効率比")
    for q in (:albedo, 0.5, 0.25)
        s = 0.0
        s2 = 0.0
        c = 0.0
        for _ in 1:200_000
            v, used = delta_sample_rr(scene, rng, l; q = q)
            s += v
            s2 += v * v
            c += used
        end
        m = s / 200_000
        v = (s2 / 200_000 - m * m) * 200_000 / (200_000 - 1)
        cm = c / 200_000
        @printf("%8s %10.5f %12.3e %8.2f %9.2f\n", string(q), m, v, cm,
                (v0 * c0) / (v * cm))
    end
end

main()
