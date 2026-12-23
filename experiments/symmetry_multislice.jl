# 対称性ペアの ρ モデルを複数時間スライスへ適用 (箱型パストレーサ)
#
# 2 つの画素位置 (スライス) それぞれで x ↔ 2x0-x の対偶ペアを作り、
# 時間平均 (2 スライスの平均) の分散を共有乱数と独立乱数で比較する。
# モデル: 効率 = 1/(1+ρ)。共有なら ρ(F) (クロス共分散込み)、独立なら ρ̄ (分散重み付き)。
#
#   julia --project=. experiments/symmetry_multislice.jl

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

function run(base, x0a, x0b, delta, n; shared)
    rng = Xoshiro(1)
    va = Float64[]
    vb = Float64[]
    pa = Float64[]
    pb = Float64[]
    for _ in 1:n
        xa = x0a + delta * (2 * rand(rng) - 1)
        xb = x0b + delta * (2 * rand(rng) - 1)
        sa = rand(rng, UInt64)
        sb = shared ? sa : rand(rng, UInt64)
        push!(va, fval(base, xa, sa))
        push!(vb, fval(base, xb, sb))
        push!(pa, (fval(base, xa, sa) + fval(base, 2 * x0a - xa, sa)) / 2)
        push!(pb, (fval(base, xb, sb) + fval(base, 2 * x0b - xb, sb)) / 2)
    end
    vs = (var(va) + var(vb) + 2 * cov(va, vb)) / 4
    vp = (var(pa) + var(pb) + 2 * cov(pa, pb)) / 4
    eff = vs / (2 * vp)
    rho = 2 * vp / vs - 1
    rhoa = var(va) > 0 ? cov(va, reverse(va)) / var(va) : 0.0
    return (vs = vs, vp = vp, eff = eff, rho = rho,
            slice_rho = (rhoa = 0.0,))
end

function main()
    base = GlassScene(; radius = 0.0)
    x0a = 0.2
    x0b = 0.6
    delta = 0.2
    n = 20_000
    @printf("%-10s %12s %12s %10s %10s\n", "結合", "Var(単一)", "Var(ペア)",
            "効率", "実効ρ")
    for shared in (false, true)
        r = run(base, x0a, x0b, delta, n; shared = shared)
        @printf("%-10s %12.3e %12.3e %10.3f %10.3f\n",
                shared ? "共有" : "独立", r.vs, r.vp, r.eff, r.rho)
    end
end

main()
