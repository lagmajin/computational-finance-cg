# julia --startup-file=no experiments/pixel_signed_cost_allocation.jl
# 正負の 1 本あたり実測時間を含めた最適配分 (M=16, 256)。
using Test, Printf

P = 2/3 + sqrt(3)/pi
N = sqrt(3)/pi - 1/3
Vp = 0.082260
Vm = 0.079465

# docs の計時 (μs / 16本): 8/8, 13/3, 14/2, 15/1.
times = ((8, 8, 17.842), (13, 3, 19.789), (14, 2, 18.776), (15, 1, 19.083))

function fit_times(rows)
    a11 = sum(r[1]^2 for r in rows)
    a12 = sum(r[1] * r[2] for r in rows)
    a22 = sum(r[2]^2 for r in rows)
    b1 = sum(r[1] * r[3] for r in rows)
    b2 = sum(r[2] * r[3] for r in rows)
    det = a11 * a22 - a12^2
    cp = (b1 * a22 - a12 * b2) / det
    cm = (a11 * b2 - a12 * b1) / det
    return cp, cm
end

function optimal_split(M, cp, cm)
    value(np) = cp * P^2 * Vp / np + cm * N^2 * Vm / (M - np)
    best = 1
    for np in 1:M-1
        if value(np) < value(best)
            best = np
        end
    end
    return best
end

cost(np, M, cp, cm) = cp * P^2 * Vp / np + cm * N^2 * Vm / (M - np)

@testset "Cost-weighted positive/negative split" begin
    cp, cm = fit_times(times)
    @test isapprox(cp, 1.22084; atol=1e-4)
    @test isapprox(cm, 1.03198; atol=1e-4)
    @test isapprox(cp / cm, 1.1830; atol=1e-3)
    # 等コストの最適 (14/2, 218/38) と費用込みの最適 (14/2, 220/36).
    @test optimal_split(16, 1.0, 1.0) == 14
    @test optimal_split(256, 1.0, 1.0) == 218
    @test optimal_split(16, cp, cm) == 14
    @test optimal_split(256, cp, cm) == 220
    # 連続最適比 n+/n- = P*sqrt(cp*Vp)/(N*sqrt(cm*Vm)).
    r = P * sqrt(cp * Vp) / (N * sqrt(cm * Vm))
    @test isapprox(r, 6.1830; atol=1e-3)
    @test isapprox(256 * r / (1 + r), 220.36; atol=0.05)
    # 費用モデルでは等コスト最適 218 の劣化は 0.07% 未満.
    base = cost(220, 256, cp, cm)
    @test isapprox(cost(218, 256, cp, cm) / base, 1.00066; atol=2e-4)
    @test isapprox(cost(217, 256, cp, cm) / base, 1.00132; atol=2e-4)
    @printf("c+ = %.5f us/path, c- = %.5f us/path, ratio = %.4f\n", cp, cm, cp / cm)
    @printf("M=256: cost-optimal %d/%d, equal-cost-optimal %d/%d\n",
            optimal_split(256, cp, cm), 256 - optimal_split(256, cp, cm),
            optimal_split(256, 1.0, 1.0), 256 - optimal_split(256, 1.0, 1.0))
end
