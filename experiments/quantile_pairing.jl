# 逆CDF (分位) ペアリングの実パストレーサ実装 (Issue #1)
#
# パイロットで r(x) = E[f(x)] を x グリッド上で推定し、
# x を r(x') ≈ 2 r̄ - r(x) となる x' と組にする (値空間の反対分位)。
# 鏡映ペア (x ↔ 2x0-x) と比較する。
#
#   julia --project=. experiments/quantile_pairing.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function fval(base::GlassScene, xpix::Float64, seed::UInt64)
    scene = GlassScene(base.albedo, base.env, (xpix, 0.0, 0.9), (0.0, 0.0, -1.0),
                       base.center, base.radius, base.ior, base.hole_radius)
    rng = Xoshiro(seed)
    return caustic_sample(scene, rng, :hole, 0.5)[1]
end

function main()
    base = GlassScene(; center = (0.2, 0.3, 0.2))
    x0 = 0.5
    delta = 0.3
    grid = collect(range(x0 - delta, x0 + delta; length = 41))

    # パイロット: r(x)
    rng = Xoshiro(1)
    r = zeros(length(grid))
    for (i, gx) in enumerate(grid)
        s = 0.0
        for _ in 1:200
            s += fval(base, gx, rand(rng, UInt64))
        end
        r[i] = s / 200
    end
    rbar = mean(r)
    @printf("r(x) の範囲: [%.4f, %.4f] (平均 %.4f)\n", minimum(r), maximum(r), rbar)
    order = sortperm(r)
    rs = r[order]
    gs = grid[order]

    # x の r を線形補間 (グリッドは x 昇順)
    function interp_r(x)
        i = searchsortedfirst(grid, x)
        i <= 1 && return r[1]
        i > length(grid) && return r[end]
        t = (x - grid[i - 1]) / (grid[i] - grid[i - 1])
        return (1 - t) * r[i - 1] + t * r[i]
    end
    # 値 v に対応する x'
    function inv_x(v)
        k = searchsortedfirst(rs, v)
        k = clamp(k, 1, length(rs))
        return gs[k]
    end

    n = 20_000
    vs = Float64[]
    vm = Float64[]
    vq = Float64[]
    for _ in 1:n
        x = x0 + delta * (2 * rand(rng) - 1)
        sd = rand(rng, UInt64)
        v1 = fval(base, x, sd)
        push!(vs, v1)
        push!(vm, (v1 + fval(base, 2 * x0 - x, sd)) / 2)
        xq = inv_x(2 * rbar - interp_r(x))
        push!(vq, (v1 + fval(base, xq, sd)) / 2)
    end
    for (name, v) in (("単一", vs), ("鏡映", vm), ("分位", vq))
        vv = var(vs)
        vp = var(v)
        rho = 2 * vp / vv - 1
        @printf("%-4s ρ = %7.3f  効率 = %7.3f\n", name, rho,
                vp > 0 ? vv / (2 * vp) : Inf)
    end
end

main()
