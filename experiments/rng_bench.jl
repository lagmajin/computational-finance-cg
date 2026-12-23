# 軽量 RNG の比較: Julia 標準 (Xoshiro + Ziggurat) vs xorshift128
#
#   julia --project=. experiments/rng_bench.jl

using Random
using Printf

mutable struct XorShift128 <: AbstractRNG
    x::UInt64
    y::UInt64
    z::UInt64
    w::UInt64
end

XorShift128(seed::Integer) =
    XorShift128(UInt64(seed), UInt64(seed) + 1, UInt64(seed) + 2, UInt64(seed) + 3)

@inline function next_u!(r::XorShift128)
    t = r.x ⊻ (r.x << 23)
    r.x = r.y
    r.y = r.z
    r.z = r.w
    r.w = r.w ⊻ (r.w >> 18) ⊻ t ⊻ (t >> 5)
    return r.w
end

@inline u01!(r::XorShift128) = (next_u!(r) >> 11) * (1.0 / 9007199254740992.0)
Random.rand(r::XorShift128) = u01!(r)
Random.rand(r::XorShift128, ::Random.SamplerType{Float64}) = u01!(r)
Random.rand(r::XorShift128, ::Random.SamplerType{UInt64}) = next_u!(r)

# 極座標法による正規乱数
mutable struct PolarNormal
    rng::XorShift128
    cached::Float64
    has::Bool
end

function normal!(p::PolarNormal)
    if p.has
        p.has = false
        return p.cached
    end
    while true
        u = 2 * u01!(p.rng) - 1
        v = 2 * u01!(p.rng) - 1
        s = u * u + v * v
        (s == 0.0 || s >= 1.0) && continue
        m = sqrt(-2 * log(s) / s)
        p.cached = v * m
        p.has = true
        return u * m
    end
end

function bench(f, n)
    f() # ウォームアップ
    t0 = time_ns()
    s = 0.0
    for _ in 1:n
        s += f()
    end
    return ((time_ns() - t0) / 1e9, s)
end

function main()
    n = 1_000_000
    a = Xoshiro(1)
    b = XorShift128(1)
    (ta, sa) = bench(() -> rand(a), n)
    (tb, sb) = bench(() -> rand(b), n)
    @printf("rand  1e6 回: Xoshiro %.4f s, xorshift128 %.4f s (比 %.2f)\n", ta, tb,
            ta / tb)
    (ta, na) = bench(() -> randn(a), n)
    pn = PolarNormal(b, 0.0, false)
    (tb, nb) = bench(() -> normal!(pn), n)
    @printf("正規 1e6 回: Xoshiro+Ziggurat %.4f s, xorshift+極座標 %.4f s (比 %.2f)\n",
            ta, tb, ta / tb)
    @printf("正規の平均: %.4f vs %.4f\n", na / n, nb / n)
end

main()
