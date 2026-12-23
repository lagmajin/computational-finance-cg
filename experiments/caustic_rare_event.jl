# コースティクスのレアイベント推定 - 重点サンプリングの効果
#
# 狙う分布 (hole = 開口そのもの, caustic = レンズを通して開口に届く方向集合) と
# 混合比 α を変えて分散と効率比を比較する。
#
#   julia --project=. experiments/caustic_rare_event.jl

using ComputationalFinanceCG
using Random
using Printf

function run(scene, rng, aim, alpha, n)
    s = 0.0
    s2 = 0.0
    esc = 0
    for _ in 1:n
        v, hit = caustic_sample(scene, rng, aim, alpha)
        s += v
        s2 += v * v
        esc += hit
    end
    m = s / n
    v = (s2 / n - m * m) * n / (n - 1)
    return (mean = m, se = sqrt(v / n), var = v, escape = esc / n)
end

function main()
    scene = GlassScene()
    n = 500_000
    prop = caustic_proposal(scene; nth = 64, nph = 128)
    @printf("コースティクス集合: %d / %d セル, 重み合計 %.3f\n\n", sum(prop.mask),
            prop.nth * prop.nph, prop.total)

    @printf("%8s %5s %12s %12s %12s %10s %10s\n", "aim", "alpha", "平均",
            "標準誤差", "分散", "開口脱出率", "効率比")
    rng = Xoshiro(7)
    base = run(scene, rng, :hole, 0.0, n)
    @printf("%8s %5.1f %12.4e %12.4e %12.4e %10.4f %10.1f\n", "naive", 0.0,
            base.mean, base.se, base.var, base.escape, 1.0)
    for (name, aim) in (("hole", :hole), ("caustic", prop),
                        ("mixed", MixedAim(prop, 0.99)))
        for alpha in (0.1, 0.5, 1.0)
            r = run(scene, rng, aim, alpha, n)
            @printf("%8s %5.1f %12.4e %12.4e %12.4e %10.4f %10.1f\n", name, alpha,
                    r.mean, r.se, r.var, r.escape, base.var / r.var)
        end
    end
end

main()
