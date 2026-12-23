# コースティクスのレアイベント推定 - 重点サンプリングの効果
#
# 狙う対象 (:hole = 開口そのもの, :sphere = 中間のガラス球) と混合比 α を変えて
# 分散と効率比を比較する。
#
#   julia --project=. experiments/caustic_rare_event.jl

using ComputationalFinanceCG
using Random
using Printf

function run(scene, rng, mode, alpha, n)
    s = 0.0
    s2 = 0.0
    esc = 0
    for _ in 1:n
        v, hit = caustic_sample(scene, rng, mode, alpha)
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
    @printf("%6s %5s %12s %12s %12s %10s %10s\n", "mode", "alpha", "平均", "標準誤差",
            "分散", "開口脱出率", "効率比")
    for mode in (:hole, :sphere)
        rng = Xoshiro(7)
        v0 = NaN
        for alpha in (0.0, 0.1, 0.3, 0.5)
            r = run(scene, rng, mode, alpha, n)
            alpha == 0.0 && (v0 = r.var)
            @printf("%6s %5.1f %12.4e %12.4e %12.4e %10.4f %10.1f\n", mode, alpha,
                    r.mean, r.se, r.var, r.escape, v0 / r.var)
        end
    end
end

main()
