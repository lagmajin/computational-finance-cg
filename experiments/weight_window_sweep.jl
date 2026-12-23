# 重み窓パラメータ (lo, hi) の掃引
#
# albedo 0.9、レベル l = 5, 8 で効率 (分散 × コスト) を比較する。
#
#   julia --project=. experiments/weight_window_sweep.jl

using ComputationalFinanceCG
using Random
using Printf

function stats(f, n)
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

function main()
    scene = GlassScene(; albedo = 0.9)
    rng = Xoshiro(3)
    n = 20_000
    for l in (5, 8)
        r0 = stats(() -> (glass_delta(scene, rng, :hole, 0.0, l), l + 1), n)
        @printf("l = %d  素朴: 平均 = %.5f, 分散 = %.3e, コスト = %.2f\n", l, r0.mean,
                r0.var, r0.cost)
        @printf("%6s %6s %10s %12s %8s %9s\n", "lo", "hi", "平均", "分散", "コスト",
                "効率比")
        best_eff = -Inf
        best_lohi = (NaN, NaN)
        for lo in (0.05, 0.1, 0.25, 0.5), hi in (0.25, 0.5, 1.0, 2.0)
            lo < hi || continue
            r = stats(() -> glass_delta_window(scene, rng, :hole, 0.5, l; lo = lo,
                                               hi = hi), n)
            eff = r0.var * r0.cost / (r.var * r.cost)
            if eff > best_eff
                best_eff = eff
                best_lohi = (lo, hi)
            end
            @printf("%6.2f %6.2f %10.5f %12.3e %8.2f %9.2f\n", lo, hi, r.mean,
                    r.var, r.cost, eff)
        end
        @printf("最良: lo = %.2f, hi = %.2f, 効率比 = %.2f\n\n", best_lohi[1],
                best_lohi[2], best_eff)
    end
end

main()
