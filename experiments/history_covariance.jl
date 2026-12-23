# 履歴混合の一般 β* 式の検証 (Issue #5)
#
# 推定 (1-β)K + βY、E[K] = μ、C = Cov(K,Y)、b = E[Y] - μ のとき
#   β* = clamp((Var(K) - C)/(Var(K) + Var(Y) - 2C + b²), 0, 1)
# が MSE 最小を与えるか、小さな同時分布の全列挙で確かめる。
# C = b = 0 なら β* = V_K/(V_K + V_Y) (従来式) に戻る。
#
#   julia --startup-file=no experiments/history_covariance.jl

using Test
using Printf
using Statistics

function beta_formula(K, Y, p)
    mK = sum(p .* K)
    mY = sum(p .* Y)
    mu = mK
    VK = sum(p .* (K .- mK) .^ 2)
    VY = sum(p .* (Y .- mY) .^ 2)
    C = sum(p .* (K .- mK) .* (Y .- mY))
    b = mY - mu
    return clamp((VK - C) / (VK + VY - 2C + b^2), 0.0, 1.0)
end

function mse_beta(K, Y, p, beta)
    mu = sum(p .* K)
    return sum(p .* ((1 - beta) .* K .+ beta .* Y .- mu) .^ 2)
end

@testset "一般 β* 式の全列挙検証" begin
    cases = [
        ("独立 (C=0, b=0)", [0.0, 1.0, 2.0], [0.5, 1.2, 1.5], fill(1 / 3, 3)),
        ("正の相関", [0.0, 1.0, 2.0], [0.1, 1.0, 2.5], fill(1 / 3, 3)),
        ("負の相関", [0.0, 1.0, 2.0], [2.5, 1.0, 0.1], fill(1 / 3, 3)),
        ("バイアスあり", [0.0, 1.0, 2.0], [1.5, 2.0, 2.8], fill(1 / 3, 3)),
        ("両方あり", [0.0, 1.0, 2.0], [2.0, 1.2, 0.3], fill(1 / 3, 3)),
    ]
    @printf("%-14s %8s %10s %10s\n", "ケース", "β* (式)", "argmin", "MSE(式)")
    for (name, K, Y, p) in cases
        bs = beta_formula(K, Y, p)
        grid = 0.0:0.001:1.0
        mses = [mse_beta(K, Y, p, beta) for beta in grid]
        amin = grid[argmin(mses)]
        @printf("%-14s %8.3f %10.3f %10.3e\n", name, bs, amin, mse_beta(K, Y, p, bs))
        @test abs(amin - bs) <= 0.002
    end

    # C = b = 0 なら従来式に戻る (Y を K と同じ平均の定数にする)
    K = [0.0, 1.0, 2.0]
    Y = [0.5, 1.2, 1.5]
    p = fill(1 / 3, 3)
    mK = sum(p .* K)
    mY = sum(p .* Y)
    VK = sum(p .* (K .- mK) .^ 2)
    C = sum(p .* (K .- mK) .* (Y .- mY))
    @test !isapprox(C, 0; atol = 1e-12)
    Yzero = repeat([mK], 3) # b = 0, Var(Y) = 0, C = 0
    @test beta_formula(K, Yzero, p) == 1.0
end
