# Exact shared-block history toy model. Run with julia experiments/history_overlap.jl
# Independent blocks have mean 1 and variance 1. K averages n blocks,
# H averages m blocks, r of which occur in K. The corrected input is g*H.
using Test

function overlap_beta(n, m, r, g=1//1)
    @assert n > 0 && m > 0 && 0 <= r <= min(n,m)
    a = 1//n
    b = g^2/m + (g-1)^2
    c = g*r/(n*m)
    d = a+b-2c
    return iszero(d) ? 0//1 : clamp((a-c)/d, 0, 1)
end

# Independently compute MSE by counting each independent noise coefficient.
function overlap_loss(n, m, r, g, w)
    a, b = (1-w)/n, w*g/m
    return (n-r)*a^2 + (m-r)*b^2 + r*(a+b)^2 + (w*(g-1))^2
end

@testset "shared blocks and gain mismatch" begin
    for n in 1:5, m in 1:5, r in 0:min(n,m), g in (1//1, 11//10, 0//1)
        w = overlap_beta(n,m,r,g)
        @test all(overlap_loss(n,m,r,g,w) <= overlap_loss(n,m,r,g,i//100) for i in 0:100)
    end
    @test overlap_beta(1,4,0) == 4//5
    @test overlap_beta(1,4,1) == 1
    @test overlap_beta(4,1,1) == 0
    @test overlap_beta(4,4,4) == 0
    @test overlap_loss(1,4,1,1//1,4//5) == 7//25
    @test overlap_loss(1,4,1,1//1,1//1) == 1//4
    @test overlap_beta(1,4,1,11//10) < 1
end
