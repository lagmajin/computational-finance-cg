# 時間方向の対偶 (動き補償) を実ガラス球トレーサで測定
#
# フレーム 2 の画素中心は x0 + δ。フレーム 1 のサンプル x に対し、
# フレーム 2 では鏡映点 2(x0+δ) - x を同じシードで評価する。
#
#   julia --project=. experiments/temporal_antithetic.jl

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
    x0 = 0.4
    w = 0.15
    n = 50_000
    rng = Xoshiro(3)
    @printf("%8s %10s %12s %10s\n", "δ", "ρ", "効率", "Var(単一)")
    for delta in (0.0, 0.1, 0.2)
        vs = Float64[]
        ps = Float64[]
        for _ in 1:n
            x = x0 + w * (2 * rand(rng) - 1)
            sd = rand(rng, UInt64)
            v1 = fval(base, x, sd)
            x2 = 2 * (x0 + delta) - x
            push!(vs, v1)
            push!(ps, (v1 + fval(base, x2, sd)) / 2)
        end
        V = var(vs)
        P = var(ps)
        rho = 2P / V - 1
        @printf("%8.2f %10.3f %12.3f %10.3e\n", delta, rho, 1 / (1 + rho), V)
    end
end

main()
