# ρ の符号の決着: 大規模サンプル (500k × 3 シードをプール)
#
#   julia --project=. experiments/rho_large.jl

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

function slice_raw(base, x0, delta, n; seed = 2)
    rng = Xoshiro(seed)
    vs = Float64[]
    ps = Float64[]
    for _ in 1:n
        x = x0 + delta * (2 * rand(rng) - 1)
        sd = rand(rng, UInt64)
        v = fval(base, x, sd)
        push!(vs, v)
        push!(ps, (v + fval(base, 2 * x0 - x, sd)) / 2)
    end
    return (vs, ps)
end

function main()
    base = GlassScene(; center = (0.2, 0.3, 0.2))
    x0 = 0.2
    delta = 0.3
    n = 500_000

    vs_all = Float64[]
    ps_all = Float64[]
    for seed in 1:3
        vs, ps = slice_raw(base, x0, delta, n; seed = seed)
        append!(vs_all, vs)
        append!(ps_all, ps)
        ms = mean(vs .^ 2)
        mp = mean(ps .^ 2)
        @printf("seed %d (n=%d): ρ = %.3f  (E[s²] = %.3e, E[p²] = %.3e)\n", seed,
                n, 2 * mp / ms - 1, ms, mp)
    end

    lo_s, hi_s = subsampling_ci(vs_all .^ 2; s = 1000)
    lo_p, hi_p = subsampling_ci(ps_all .^ 2; s = 1000)
    ms = mean(vs_all .^ 2)
    mp = mean(ps_all .^ 2)
    @printf("\nプール n = %d: ρ = %.3f, CI [%.3f, %.3f]\n", length(vs_all),
            2 * mp / ms - 1, 2 * lo_p / hi_s - 1, 2 * hi_p / lo_s - 1)
end

main()
