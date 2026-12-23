# 重み窓 (分裂 + ロシアンルーレット) 付き推定器の効率
#
# albedo 0.9 で、レベルごとに
#   効率 = 分散 × 1 サンプルあたりのコスト
# を比較する (効率比 > 1 なら素朴より良い)。
#
#   julia --project=. experiments/weight_window.jl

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
    for l in (2, 5, 8)
        methods = [
            ("素朴", () -> (glass_delta(scene, rng, :hole, 0.0, l), l + 1)),
            ("浅IS", () -> (glass_delta(scene, rng, :hole, 0.5, l), l + 1)),
            ("深IS", () -> (glass_delta(scene, rng, :hole, 0.5, l; deep = true), l + 1)),
            ("窓付き", () -> glass_delta_window(scene, rng, :hole, 0.5, l; lo = 0.25,
                                               hi = 1.0)),
        ]
        @printf("l = %d\n", l)
        r0 = nothing
        for (name, f) in methods
            r = stats(f, n)
            name == "素朴" && (r0 = r)
            @printf("  %-6s 平均 = %9.5f  分散 = %10.3e  コスト = %6.2f  効率比 = %7.2f\n",
                    name, r.mean, r.var, r.cost, (r0.var * r0.cost) / (r.var * r.cost))
        end
    end

    # 全レベルでの MLMC コスト代理 2 ε^{-2} (Σ_l √(V_l C_l))² の比較
    L = 20
    eps = 1e-3
    n2 = 2_000
    function cost_proxy(f)
        S = 0.0
        for l in 0:L
            s = 0.0
            s2 = 0.0
            c = 0.0
            for _ in 1:n2
                v, cost = f(l)
                s += v
                s2 += v * v
                c += cost
            end
            m = s / n2
            v = (s2 / n2 - m * m) * n2 / (n2 - 1)
            S += sqrt(v * (c / n2))
        end
        return 2 / eps^2 * S^2
    end
    c_naive = cost_proxy(l -> (glass_delta(scene, rng, :hole, 0.0, l), l + 1))
    c_win = cost_proxy(l -> glass_delta_window(scene, rng, :hole, 0.5, l; lo = 0.25,
                                              hi = 1.0))
    highs = [1.0 * 0.9^b for b in 0:L]
    c_win2 = cost_proxy(l -> glass_delta_window(scene, rng, :hole, 0.5, l; hi = highs))
    @printf("\nMLMC コスト代理 (L=%d, ε=%.0e): 素朴 = %.3e, 窓 = %.3e (比 %.2f), 窓(hi スケール) = %.3e (比 %.2f)\n",
            L, eps, c_naive, c_win, c_win / c_naive, c_win2, c_win2 / c_naive)

    # 混合提案 (開口 + コースティクス) と重み窓の組み合わせ
    prop = caustic_proposal(scene; nth = 64, nph = 128)
    mixed = MixedAim(prop, 0.99)
    @printf("\n混合提案との組み合わせ (n = %d):\n", n)
    for l in (5, 8)
        r0 = stats(() -> (glass_delta(scene, rng, :hole, 0.0, l), l + 1), n)
        r1 = stats(() -> glass_delta_window(scene, rng, :hole, 0.5, l), n)
        r2 = stats(() -> glass_delta_window(scene, rng, mixed, 0.5, l), n)
        @printf("  l = %d  窓(開口): 平均 %.5f 効率比 %6.2f   窓(混合): 平均 %.5f 効率比 %6.2f\n",
                l, r1.mean, (r0.var * r0.cost) / (r1.var * r1.cost), r2.mean,
                (r0.var * r0.cost) / (r2.var * r2.cost))
    end

    # 最適 RR (残り分散・コスト基準) と重み窓の比較
    S = glass_rr_second_moments(scene, rng, 8; npilot = 20_000)
    @printf("\n最適 RR vs 重み窓:\n")
    for l in (5, 8)
        r0 = stats(() -> (glass_delta(scene, rng, :hole, 0.0, l), l + 1), n)
        rw = stats(() -> glass_delta_window(scene, rng, :hole, 0.5, l), n)
        @printf("  l = %d  窓: %6.2f", l, (r0.var * r0.cost) / (rw.var * rw.cost))
        for lambda in (0.1, 1.0, 10.0)
            rr = stats(() -> glass_delta_rr(scene, rng, :hole, 0.5, l, S;
                                           lambda = lambda), n)
            eff = iszero(rr.var) ? Inf : (r0.var * r0.cost) / (rr.var * rr.cost)
            @printf("   RR λ=%.1f: %6.2f (平均 %.5f)", lambda, eff, rr.mean)
        end
        @printf("\n")
    end

    # ハイブリッド窓: 分裂は hi のまま、ルーレットだけ S_m 基準
    @printf("\nハイブリッド窓 (分裂 = hi、ルーレット = S_m):\n")
    for l in (5, 8)
        r0 = stats(() -> (glass_delta(scene, rng, :hole, 0.0, l), l + 1), n)
        rw = stats(() -> glass_delta_window(scene, rng, :hole, 0.5, l), n)
        @printf("  l = %d  窓: %6.2f", l, (r0.var * r0.cost) / (rw.var * rw.cost))
        for lambda in (0.1, 1.0, 10.0)
            rh = stats(() -> glass_delta_window_hybrid(scene, rng, :hole, 0.5, l,
                                                      S; lambda = lambda), n)
            eff = iszero(rh.var) ? Inf : (r0.var * r0.cost) / (rh.var * rh.cost)
            @printf("   混合 λ=%.1f: %6.2f (平均 %.5f)", lambda, eff, rh.mean)
        end
        @printf("\n")
    end

    # レベル依存の窓: n を増やして l=8 で集中比較 (分散推定の安定化)
    n2 = 200_000
    l = 8
    r0 = stats(() -> (glass_delta(scene, rng, :hole, 0.0, l), l + 1), n2)
    lows = [0.10 * 0.9^b for b in 0:(l - 1)]
    highs = [1.0 * 0.9^b for b in 0:(l - 1)]
    r1 = stats(() -> glass_delta_window(scene, rng, :hole, 0.5, l), n2)
    r2 = stats(() -> glass_delta_window(scene, rng, :hole, 0.5, l; lo = lows,
                                       hi = highs), n2)
    @printf("\nレベル依存の窓 (l=%d, n=%d): 固定 %6.2f  (lo,hi)スケール %6.2f\n", l,
            n2, (r0.var * r0.cost) / (r1.var * r1.cost),
            (r0.var * r0.cost) / (r2.var * r2.cost))
end

main()
