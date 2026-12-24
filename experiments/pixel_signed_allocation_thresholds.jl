# julia --startup-file=no experiments/pixel_signed_allocation_thresholds.jl
# 2 領域の整数最適配分が切り替わる厳密なしきい値 T_k = k(k+1)/((M-k)(M-k-1))。
using Test, Printf

threshold(M, k) = (k*(k+1)) // ((M-k)*(M-k-1))

# a = a/b (b = 1) に対する a/n + 1/(M-n) の全整数最小点。
function argmins(a, M)
    vals = [a/n + 1//(M-n) for n in 1:M-1]
    m = minimum(vals)
    return [n for n in 1:M-1 if vals[n] == m]
end

@testset "Exact rational transition thresholds" begin
    for M in (16, 256)
        ks = M == 16 ? (1:14) : [1, 2, 3, 10, 50, 100, 150, 200, 217, 218, 230, 250, 254]
        for k in ks
            lo = k == 1 ? 0//1 : threshold(M, k-1)
            hi = threshold(M, k)
            mid = (lo + hi) / 2
            @test argmins(mid, M) == [k]
            if k <= M - 2
                @test argmins(hi, M) == [k, k+1]
            end
        end
    end
    # q = (P/N)^2 v に直した v の区間。
    P = 2/3 + sqrt(3)/pi
    N = sqrt(3)/pi - 1/3
    c = (N/P)^2
    @test isapprox(c * threshold(256, 216), 0.9625; atol=1e-3)
    @test isapprox(c * threshold(256, 217), 1.0225; atol=1e-3)
    @test isapprox(c * threshold(256, 218), 1.0877; atol=1e-3)
    @test isapprox(c * threshold(16, 13), 0.9717; atol=1e-3)
    @test isapprox(c * threshold(16, 14), 3.3635; atol=1e-3)
end
