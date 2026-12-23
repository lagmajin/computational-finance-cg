# Finite pilot noise in the squared mean difference for history blending.
# Run with julia experiments/history_pilot_floor.jl
using Test

function pilot_floor(n, bias)
    raw = Rational{Int}[]
    for signs in 0:(2^n-1)
        d = [bias + (isodd(signs >> j) ? 1 : -1) for j in 0:n-1]
        avg = sum(d)/n
        s2 = sum((x-avg)^2 for x in d)/(n-1)
        push!(raw, avg^2 - s2/n)
    end
    return sum(raw)/length(raw), sum(max.(raw,0))/length(raw)
end

@testset "squared mean difference with finite independent pilots" begin
    for n in 2:8, bias in (0//1, 1//4, 1//1)
        signed, clipped = pilot_floor(n, bias)
        @test signed == bias^2
        @test clipped >= signed
    end
    # No systematic shift. Four independent pilot differences are ±1.
    # After subtracting sampling variance, only all-equal draws stay positive.
    @test pilot_floor(4,0//1) == (0,1//8)
end
