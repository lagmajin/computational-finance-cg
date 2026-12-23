# 時間方向の対偶 (動き補償) を実ガラス球トレーサで測定 - 複数シード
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
    deltas = (0.0, 0.1, 0.2)
    nseed = 3
    @printf("%8s %6s %10s %10s\n", "δ", "seed", "ρ", "効率")
    for delta in deltas
        rhos = Float64[]
        for seed in 1:nseed
            rng = Xoshiro(seed)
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
            push!(rhos, rho)
            @printf("%8.2f %6d %10.3f %10.3f\n", delta, seed, rho, 1 / (1 + rho))
        end
        @printf("   → δ=%.2f: ρ = %.3f ± %.3f (効率 %.3f)\n", delta,
                mean(rhos), std(rhos) / sqrt(nseed), 1 / (1 + mean(rhos)))
    end
end

main()
