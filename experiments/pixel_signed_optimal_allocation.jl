# julia --startup-file=no experiments/pixel_signed_optimal_allocation.jl
# 固定本数を正負の領域へ分けるときの最小分散配分 (既知分散)。
using Test, Printf

P = 2/3 + sqrt(3)/pi
N = sqrt(3)/pi - 1/3
Vp = 0.082260
Vm = 0.079465

variance(nplus, M) = P^2 * Vp / nplus + N^2 * Vm / (M - nplus)

function optimal_split(M)
    best = 1
    for nplus in 1:M-1
        if variance(nplus, M) < variance(best, M)
            best = nplus
        end
    end
    return best
end

@testset "Fixed-budget positive/negative split" begin
    @test isapprox(P - N, 1.0; atol=1e-12)
    ratio = P * sqrt(Vp) / (N * sqrt(Vm))
    @test isapprox(ratio, 5.6847; atol=1e-3)
    # 16 本: 連続最適は 13.61 本、整数最小は 14/2。
    @test optimal_split(16) == 14
    @test variance(14, 16) < variance(13, 16)
    @test variance(14, 16) < variance(15, 16)
    # 256 本: 連続最適は 217.70 本、整数最小は 218/38。
    @test optimal_split(256) == 218
    @test variance(218, 256) < variance(217, 256)
    @test variance(218, 256) < variance(219, 256)
    @printf("M=16: optimal %d/%d, variance %.10g\n",
            optimal_split(16), 16 - optimal_split(16),
            variance(optimal_split(16), 16))
    @printf("M=256: optimal %d/%d, variance %.10g\n",
            optimal_split(256), 256 - optimal_split(256),
            variance(optimal_split(256), 256))
    @printf("continuous ratio P*sqrt(Vp)/(N*sqrt(Vm)) = %.6f\n", ratio)
end
