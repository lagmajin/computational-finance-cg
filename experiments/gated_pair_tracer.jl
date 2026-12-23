# ゲート付き対偶ペアの ρ をガラス球パストレーサで測定
#
# y = (a f(x) + b f(1-x))/2 (ゲート a,b ∈ {0,2} をペアで共有、重みは逆確率補正)。
# 平均コストは 1 評価なので、単一サンプルと同コストで効率 = Var(単一)/Var(y)。
# ρ_g = 2 Var(y)/Var(単一) - 1 とすると効率 = 1/(1+ρ_g)。
# ゲート付きでは ρ_g > 1 も起こり得る (ゲートが分散を足すため)。
#
#   julia --project=. experiments/gated_pair_tracer.jl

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
    x0 = 0.2
    delta = 0.3
    n = 50_000
    rng = Xoshiro(9)
    ys = Float64[]
    ss = Float64[]
    for _ in 1:n
        x = x0 + delta * (2 * rand(rng) - 1)
        sd = rand(rng, UInt64)
        a = rand(rng) < 0.5 ? 0.0 : 2.0
        b = rand(rng) < 0.5 ? 0.0 : 2.0
        v1 = fval(base, x, sd)
        v2 = (a + b > 0) ? fval(base, 2 * x0 - x, sd) : 0.0
        push!(ys, (a * v1 + b * v2) / 2)
        push!(ss, v1)
    end
    Vy = var(ys)
    Vs = var(ss)
    rho_g = 2 * Vy / Vs - 1
    @printf("ゲート別々 (実): ρ_g = %.3f, 効率 = %.3f, 2/(1+ρ_g) = %.3f\n", rho_g,
            Vs / Vy, 2 / (1 + rho_g))

    # ペア内でゲートを共有: y = a (f(x) + f(1-x)) / 2
    ysh = Float64[]
    for _ in 1:n
        x = x0 + delta * (2 * rand(rng) - 1)
        sd = rand(rng, UInt64)
        a = rand(rng) < 0.5 ? 0.0 : 2.0
        a == 0.0 && (push!(ysh, 0.0); continue)
        v1 = fval(base, x, sd)
        v2 = fval(base, 2 * x0 - x, sd)
        push!(ysh, a * (v1 + v2) / 2)
    end
    Vsh = var(ysh)
    rho_sh = 2 * Vsh / Vs - 1
    @printf("ゲート共有 (実): ρ_g = %.3f, 効率 = %.3f, 2/(1+ρ_g) = %.3f\n", rho_sh,
            Vs / Vsh, 2 / (1 + rho_sh))
end

main()
