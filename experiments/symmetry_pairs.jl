# 対称性ペアの時間平均モデル (Issue #1/#3 の延長)
#
# 画素内で x ↔ 1-x を組にするとき、効率は
#   効率 = Var(単一) / (2 Var(ペア平均)) = 1 / (1 + ρ)
# で決まる (ρ = f(x) と f(1-x) の相関)。
#   ρ = -1 (反対称): 分散 0、ρ = 0: 中立、ρ = +1 (対称): 2 倍損。
#
#   julia --project=. experiments/symmetry_pairs.jl

using Test
using Printf

function stats(f, u)
    n = length(u)
    vals = f.(u)
    m = sum(vals) / n
    v = sum((vals .- m) .^ 2) / (n - 1)
    paired = [(f(x) + f(1 - x)) / 2 for x in u]
    mp = sum(paired) / n
    vp = sum((paired .- mp) .^ 2) / (n - 1)
    cov = sum((vals .- m) .* (reverse(vals) .- m)) / (n - 1)
    rho = v > 0 ? cov / v : 0.0
    eff = vp > 0 ? v / (2 * vp) : Inf
    return (rho = rho, eff = eff, v = v, vp = vp)
end

@testset "対称性ペア: 効率 = 1/(1+ρ)" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    functions = [
        ("段差 (反対称)", x -> x < 0.5),
        ("中央の帯 (対称)", x -> abs(x - 0.5) < 0.25),
        ("ランプ (反対称)", x -> x),
        ("混合 (対称寄り)", x -> 0.5 + 0.4 * (x - 0.5)^2),
        ("非対称", x -> x < 0.3 ? 1.0 : 0.2),
    ]
    @printf("%-16s %10s %10s %10s %8s\n", "f", "ρ", "効率", "1/(1+ρ)", "Var(ペア)")
    for (name, f) in functions
        r = stats(f, u)
        @printf("%-16s %10.3f %10.3f %10.3f %8.2e\n", name, r.rho, r.eff,
                1 / (1 + r.rho), r.vp)
        if r.vp > 0
            @test isapprox(r.eff, 1 / (1 + r.rho); atol = 1e-10)
        else
            @test r.rho ≈ -1
        end
    end
end
