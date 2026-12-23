# CRN (共通乱数) による窓変種のペア比較
#
# 各パス k で全変種を同一シード Xoshiro(k) で評価する。
# 分散差は Var(a) - Var(b) = E[(a-b)(a+b)] - (ma^2 - mb^2) で推定する。
# 差 (a-b) が小さいので、周辺分散より遥かに低ノイズに比較できる。
#
#   julia --project=. experiments/weight_window_paired.jl

using ComputationalFinanceCG
using Random
using Printf

function paired(fa, fb, n)
    sa = 0.0
    sa2 = 0.0
    sb = 0.0
    sb2 = 0.0
    sds = 0.0
    sds2 = 0.0
    ca = 0.0
    cb = 0.0
    for k in 1:n
        ra = Xoshiro(k)
        rb = Xoshiro(k)
        va, cak = fa(ra)
        vb, cbk = fb(rb)
        sa += va
        sa2 += va * va
        sb += vb
        sb2 += vb * vb
        ds = (va - vb) * (va + vb)
        sds += ds
        sds2 += ds * ds
        ca += cak
        cb += cbk
    end
    ma = sa / n
    mb = sb / n
    va = (sa2 / n - ma * ma) * n / (n - 1)
    vb = (sb2 / n - mb * mb) * n / (n - 1)
    mds = sds / n
    se_ds = sqrt(max((sds2 / n - mds * mds) / (n - 1), 0.0))
    return (mean_a = ma, mean_b = mb, var_a = va, var_b = vb,
            dvar = mds - (ma - mb) * (ma + mb), se_dvar = se_ds,
            cost_a = ca / n, cost_b = cb / n)
end

function report(name, p)
    @printf("%s\n", name)
    @printf("  平均   : %.5f vs %.5f\n", p.mean_a, p.mean_b)
    @printf("  分散   : %.3e vs %.3e  (周辺推定はノイズ大)\n", p.var_a, p.var_b)
    @printf("  ΔVar(A-B) = %+.3e ± %.3e  (ペア推定)  → %s\n", p.dvar,
            p.se_dvar,
            abs(p.dvar) < 2 * p.se_dvar ? "有意差なし" :
            p.dvar > 0 ? "B が優位" : "A が優位")
    @printf("  コスト : %.2f vs %.2f\n\n", p.cost_a, p.cost_b)
end

function main()
    scene = GlassScene(; albedo = 0.9)
    l = 8
    n = 50_000
    highs = [1.0 * 0.9^b for b in 0:(l - 1)]
    lows = [0.10 * 0.9^b for b in 0:(l - 1)]

    base = r -> glass_delta_window(scene, r, :hole, 0.5, l)
    variants = [
        ("固定 vs (lo,hi) スケール",
         r -> glass_delta_window(scene, r, :hole, 0.5, l; lo = lows, hi = highs)),
        ("固定 vs hi のみスケール",
         r -> glass_delta_window(scene, r, :hole, 0.5, l; hi = highs)),
        ("固定 vs lo = 0.05",
         r -> glass_delta_window(scene, r, :hole, 0.5, l; lo = 0.05)),
    ]
    for (name, fb) in variants
        report(name, paired(base, fb, n))
    end
end

main()
