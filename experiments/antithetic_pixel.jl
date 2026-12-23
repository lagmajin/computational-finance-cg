# Issue #1 の知見の応用: 画素内の対偶ペアリングが分散を増やす条件
#
# 画素 = 床の区間 [x0 - δ, x0 + δ]。カメラ x 座標をずらして床の点 x を変え、
# 対偶ペア (x, 2 x0 - x) で共有乱数を使う。
# 開口像の中心 (x0 = 0) では被積分関数が対称で、Issue #1 の「中央の帯」に相当。
#
# 効率比 = Var(単一) / (2 Var(ペア平均))。1 未満なら対偶が損。
#
#   julia --project=. experiments/antithetic_pixel.jl

using ComputationalFinanceCG
using Random
using Printf

function fval(base::GlassScene, xpix::Float64, seed::UInt64)
    scene = GlassScene(base.albedo, base.env, (xpix, 0.0, 0.9), (0.0, 0.0, -1.0),
                       base.center, base.radius, base.ior, base.hole_radius)
    rng = Xoshiro(seed)
    return caustic_sample(scene, rng, :hole, 0.5)[1]
end

function pair_stats(base, x0, delta, n)
    s = 0.0
    s2 = 0.0
    sp = 0.0
    sp2 = 0.0
    for k in 1:n
        r = Xoshiro(k)
        x = x0 + delta * (2 * rand(r) - 1)
        seed = rand(r, UInt64)
        v1 = fval(base, x, seed)
        v2 = fval(base, 2 * x0 - x, seed)
        s += v1
        s2 += v1 * v1
        pm = (v1 + v2) / 2
        sp += pm
        sp2 += pm * pm
    end
    m = s / n
    v = (s2 / n - m * m) * n / (n - 1)
    mp = sp / n
    vp = (sp2 / n - mp * mp) * n / (n - 1)
    return (single_mean = m, pair_mean = mp, single_var = v, pair_var = vp,
            eff = v / (2 * vp))
end

function main()
    base = GlassScene(; radius = 0.0) # 球なし = 対称なシーン
    delta = 0.2
    n = 50_000
    @printf("%8s %12s %12s %12s %12s %8s\n", "x0", "単一平均", "ペア平均", "単一分散",
            "ペア分散", "効率比")
    for x0 in (0.0, 0.2, 0.4, 0.6)
        r = pair_stats(base, x0, delta, n)
        @printf("%8.2f %12.5f %12.5f %12.3e %12.3e %8.2f\n", x0, r.single_mean,
                r.pair_mean, r.single_var, r.pair_var, r.eff)
    end
end

main()
