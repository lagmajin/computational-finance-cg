# julia experiments/camera_pair_roulette.jl
# Uniform subpixel midpoints, two paths per estimate, independent Bernoulli gates.
using Test, Statistics
u = (collect(0:3) .+ 0.5) ./ 4
for (name, f, expected) in [("edge", x -> x < 0.5, (0.125, 0., 0.375, 0.25)),
                            ("stripe", x -> abs(x-0.5) < 0.25, (0.125, 0.25, 0.375, 0.5))]
    function estimate(pair, gate)
        gates = gate ? (0, 2) : (1,)
        y = [(a*f(x) + b*f(pair ? 1-x : z))/2 for x in u, z in u, a in gates, b in gates]
        @test mean(y) == 0.5
        var(y; corrected=false)
    end
    v = (estimate(false,false), estimate(true,false), estimate(false,true), estimate(true,true))
    @test v == expected
    println(name, " independent / paired / gated / both = ", v)
end

# Pair mean variance P, independent constant-probability gates on X only.
# D = E[X^2]/2. Synthetic cost a+b*q per pair, no setup or gate overhead.
function efficiency(q, P, D, a, b)
    (P + D*(1/q-1)) * (a+b*q)
end
for (P, D, expected) in [(1., 0.25, 1/3), (0.25, 0.25, 1.), (0.125, 0.25, 1.)]
    a, b = 1., 3.
    q = P <= D ? 1. : min(1., sqrt(a*D/(b*(P-D))))
    @test q ≈ expected
    @test efficiency(q,P,D,a,b) <= minimum(efficiency(t,P,D,a,b) for t in (1:3000) ./ 3000) + 1e-12
    println("P=", P, " q=", q, " variance times cost=", efficiency(q,P,D,a,b))
end
