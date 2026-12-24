# julia --startup-file=no experiments/hmm_switching_filter.jl
# マルコフ切替する平均 (可視/遮蔽) の最適追跡: 2 状態 HMM の forward フィルタ。
# 状態 s in {0,1}, 平均 mu[s], 観測 K = mu[s] + N(0,V), 遷移確率 pSwitch。
# EWMA e = beta*e + (1-beta)*K は固定ゲインの追跡だが、平均の跳躍に対して
# ラグと安定時のノイズのトレードオフがある。HMM 事後平均 E[mu_t | K_1:t] は
# このモデルの MSE 最適推定量 (条件付き平均の最適性)。
using Test, Printf

gauss_pdf(x, mu, V) = exp(-(x - mu)^2 / (2V)) / sqrt(2*pi*V)

transition(p) = [1-p p; p 1-p]

function forward_step(pi, K, mu, V, A)
    pred0 = A[1,1]*pi[1] + A[2,1]*pi[2]
    pred1 = A[1,2]*pi[1] + A[2,2]*pi[2]
    w0 = pred0 * gauss_pdf(K, mu[1], V)
    w1 = pred1 * gauss_pdf(K, mu[2], V)
    s = w0 + w1
    pi_new = [w0/s, w1/s]
    return pi_new, pi_new[1]*mu[1] + pi_new[2]*mu[2]
end

@testset "HMM switching filter" begin
    p = 0.1
    mu = [1.0, 2.0]
    V = 1.0
    A = transition(p)

    # 遷移行列は行確率。
    @test all(isapprox.(sum(A, dims=2), 1.0))
    @test A ≈ [0.9 0.1; 0.1 0.9]

    # 一様事前, K = mu[2] の 1 ステップ事後:
    # pi1 = phi(0)/(phi(0)+phi(mu2-mu1))。
    pi0 = [0.5, 0.5]
    pi1, mean1 = forward_step(pi0, mu[2], mu, V, A)
    analytic = gauss_pdf(0.0, 0.0, V) /
               (gauss_pdf(0.0, 0.0, V) + gauss_pdf(mu[2]-mu[1], 0.0, V))
    @test isapprox(pi1[2], analytic; atol=1e-3)
    @test isapprox(analytic, 0.6225; atol=1e-3)
    @test mu[1] <= mean1 <= mu[2]
    @test isapprox(sum(pi1), 1.0)

    # 任意の観測列で forward は正規化され、平均は mu の凸結合。
    post = [0.5, 0.5]
    for K in (1.0, 2.0, 1.5, 2.0, 0.0, 3.0)
        newpost, m = forward_step(post, K, mu, V, A)
        post[1] = newpost[1]
        post[2] = newpost[2]
        @test all(0.0 .<= post .<= 1.0)
        @test isapprox(sum(post), 1.0; atol=1e-12)
        @test mu[1] - 1e-12 <= m <= mu[2] + 1e-12
        @test isapprox(m, post[1]*mu[1] + post[2]*mu[2]; atol=1e-12)
    end

    # 対称なので K が高いほど状態 1 の事後確率が高い。
    lo, _ = forward_step([0.5,0.5], mu[1], mu, V, A)
    hi, _ = forward_step([0.5,0.5], mu[2], mu, V, A)
    @test hi[2] > lo[2]

    @printf("one-step posterior P(state=hi | K=mu_hi) = %.4f\n", analytic)
end
