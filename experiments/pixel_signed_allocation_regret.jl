# julia --startup-file=no experiments/pixel_signed_allocation_regret.jl
# 正負の分散比を変えたときの P:N 固定配分の最適性からのずれ。
using Test, Printf

P = 2/3 + sqrt(3)/pi
N = sqrt(3)/pi - 1/3

variance(nplus, M, v) = P^2 * v / nplus + N^2 / (M - nplus)

function optimal_split(M, v)
    best = 1
    for nplus in 1:M-1
        if variance(nplus, M, v) < variance(best, M, v)
            best = nplus
        end
    end
    return best
end

fixed_split(M, p0) = clamp(round(Int, M * p0), 1, M - 1)

@testset "Fixed P:N allocation across variance ratios" begin
    p0 = P / (P + N)
    @test isapprox(p0, 0.84819157; atol=1e-8)
    @test fixed_split(256, p0) == 217
    # 等分散なら P:N は連続最適と一致し、整数でも 217/39 が最適。
    @test optimal_split(256, 1.0) == 217
    @test variance(217, 256, 1.0) < variance(216, 256, 1.0)
    @test variance(217, 256, 1.0) < variance(218, 256, 1.0)
    # 分散比 v = V+/V- を変えたときの整数最適と固定 217/39 の分散比。
    for (v, nopt, r) in ((0.1, 163, 1.3385), (0.25, 189, 1.0958), (0.5, 204, 1.0191),
                         (1.0, 217, 1.0), (1.035, 218, 1.00004), (2.0, 227, 1.0124),
                         (4.0, 235, 1.0382))
        @test optimal_split(256, v) == nopt
        @test isapprox(variance(217, 256, v) / variance(nopt, 256, v), r; rtol=2e-3)
    end
    # 連続最適の分散比 (固定 p0 対 最適 p*) は v = 1 で厳密に 1。
    ratio_pn = P / N
    for v in (0.1, 1.0, 10.0)
        a = ratio_pn^2 * v
        b = 1.0
        R = (a / p0 + b / (1 - p0)) / (sqrt(a) + sqrt(b))^2
        @test (v == 1.0 ? isapprox(R, 1.0; atol=1e-12) : R > 1.0)
    end
    @printf("v=1: optimal split %d/%d, fixed-PN variance ratio = %.6f\n",
            optimal_split(256, 1.0), 256 - optimal_split(256, 1.0),
            variance(217, 256, 1.0) / variance(optimal_split(256, 1.0), 256, 1.0))
end
