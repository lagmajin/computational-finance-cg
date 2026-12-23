# サブサンプリング CI のブロックサイズ s の妥当性
#
# 区間 [θ̂ - q975/√n, θ̂ - q025/√n] が点推定 θ̂ を含むのは q025 ≤ 0 ≤ q975 のとき。
# 重い裾では θ̂ が数個の巨大サンプルに支配され、ほぼ全ブロック平均が θ̂ 未満に
# なり得る (q975 < 0) → 区間が θ̂ の上側にずれる。
#
#   julia --project=. experiments/subsampling_validity.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function diagnose(x; s)
    n = length(x)
    b = n ÷ s
    theta = mean(x)
    blocks = [mean(@view x[(k - 1) * s + 1:k * s]) for k in 1:b]
    z = sqrt(n) .* (blocks .- theta)
    q = quantile(z, (0.025, 0.975))
    lo = theta - q[2] / sqrt(n)
    hi = theta - q[1] / sqrt(n)
    return (lo = lo, hi = hi, contains = lo <= theta <= hi,
            frac_below = mean(blocks .< theta), width = hi - lo)
end

function table(name, x)
    @printf("%s (n=%d, 平均=%.4f):\n", name, length(x), mean(x))
    @printf("%8s %6s %12s %12s %8s %12s\n", "s", "b", "下限", "上限", "含む?",
            "ブロック<平均")
    for s in (100, 300, 1000, 3000, 10_000, 30_000)
        r = diagnose(x; s = s)
        @printf("%8d %6d %12.4f %12.4f %8s %12.3f\n", s, length(x) ÷ s, r.lo,
                r.hi, string(r.contains), r.frac_below)
    end
    @printf("\n")
end

function fval(base::GlassScene, xpix::Float64, seed::UInt64)
    scene = GlassScene(base.albedo, base.env, (xpix, 0.0, 0.9), (0.0, 0.0, -1.0),
                       base.center, base.radius, base.ior, base.hole_radius)
    rng = Xoshiro(seed)
    return caustic_sample(scene, rng, :hole, 0.5)[1]
end

function main()
    rng = Xoshiro(1)
    xp = [(1 - rand(rng))^(-1 / 1.5) for _ in 1:200_000]
    table("Pareto(1.5) 合成", xp)

    base = GlassScene(; center = (0.2, 0.3, 0.2))
    rng2 = Xoshiro(2)
    vs = Float64[]
    for _ in 1:200_000
        x = 0.2 + 0.3 * (2 * rand(rng2) - 1)
        sd = rand(rng2, UInt64)
        push!(vs, fval(base, x, sd))
    end
    table("ガラス画素 v²", vs .^ 2)
end

main()
