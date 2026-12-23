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
using Random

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

# 同一標本から β を選ぶと in-sample の MSE は楽観的になる。
# 真のパラメータでの MSE (out-of-sample) と比べて測る。
@testset "同一標本からの β 選択バイアス" begin
    rng = Xoshiro(1)
    VK = 1.0
    VH = 1.0
    g = 2.0
    beta_true = VK / (VK + g^2 * VH)
    mse_true(b) = (1 - b)^2 * VK + b^2 * g^2 * VH
    @printf("\n%8s %12s %12s %12s\n", "n", "oracle", "out-of-sample", "in-sample")
    for n in (100, 1000, 10_000)
        R = 200
        m_out = 0.0
        m_in = 0.0
        for _ in 1:R
            K = randn(rng, n)
            H = randn(rng, n)
            Y = g .* H
            mK = mean(K)
            mY = mean(Y)
            vK = var(K)
            vY = var(Y)
            c = cov(K, Y)
            b = mY - mK
            bh = clamp((vK - c) / (vK + vY - 2c + b^2), 0.0, 1.0)
            m_out += mse_true(bh)
            m_in += (1 - bh)^2 * vK + bh^2 * vY + 2 * bh * (1 - bh) * c + bh^2 * b^2
        end
        @printf("%8d %12.4f %12.4f %12.4f\n", n, mse_true(beta_true), m_out / R,
                m_in / R)
        # out-of-sample は oracle より悪くない程度、in-sample は oracle 以下 (楽観的)
        @test m_out / R >= mse_true(beta_true) - 1e-6
        @test m_in / R <= mse_true(beta_true) + 1e-2
    end
end

# 短い履歴の交差モーメント推定: 直近 T 個の (K, Y) から β̂ を更新し続ける
@testset "短い履歴の交差モーメント推定" begin
    rng = Xoshiro(2)
    VK = 1.0
    VH = 1.0
    g = 2.0
    beta_true = VK / (VK + g^2 * VH)
    mse_true(b) = (1 - b)^2 * VK + b^2 * g^2 * VH
    nstream = 20_000
    Ks = randn(rng, nstream)
    Hs = randn(rng, nstream)
    Ys = g .* Hs
    @printf("\n%6s %14s %12s\n", "T", "MSE(短履歴)", "oracle")
    for T in (10, 30, 100)
        m = 0.0
        cnt = 0
        for t in T:nstream
            Kw = @view Ks[t - T + 1:t]
            Yw = @view Ys[t - T + 1:t]
            mK = mean(Kw)
            mY = mean(Yw)
            vK = var(Kw)
            vY = var(Yw)
            c = cov(Kw, Yw)
            b = mY - mK
            den = vK + vY - 2c + b^2
            bh = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
            m += mse_true(bh)
            cnt += 1
        end
        @printf("%6d %14.4f %12.4f\n", T, m / cnt, mse_true(beta_true))
        @test m / cnt >= mse_true(beta_true) - 1e-6
    end
end
