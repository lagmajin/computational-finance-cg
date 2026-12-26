# julia --startup-file=no experiments/gamma_poisson_rate.jl
# Gamma-Poisson 共役 (ポアソン率 λ の Gamma 事後) の exact core。
# ヒット数 k・露出 t の Poisson 尤度 e^{-λt}(λt)^k/k! に事前 λ~Gamma(α,β) (rate β)。
# 事後 λ|k ~ Gamma(α+k, β+t), 平均 (α+k)/(β+t)。
# Bernoulli 確率の Beta-Binomial (beta_binomial_credible.jl) の「计数・レアヒット率」版で、
# Poisson/Le Cam/Chernoff/inverse-binomial/tail-floor の深い MLMC ヒット率推論に対応する。
# Bühlmann credibility (credibility_shrinkage.jl) と同じ z=t/(β+t) の縮小形になる。
using Test, Printf

# Gamma(shape α, rate β) 事前、Poisson(k | λ, 露出 t)。
posterior_gamma(k, t, alpha, beta) = (alpha + k, beta + t)   # (shape, rate)
post_mean(a, b) = a / b
post_var(a, b) = a / b^2
credibility_z(t, beta) = t / (beta + t)
prior_mean(alpha, beta) = alpha / beta

@testset "Gamma-Poisson conjugate: rate posterior and credibility shrinkage" begin
    alpha, beta = 1//1, 1//1   # Rational で / を厳密 Rational に (Int/Int の Float 化を避ける)

    # ゼロヒット k=0, 大露出 t=2000: 事後 Gamma(1, 2001), 平均 1/2001 (>0 に正則化)。
    k, t = 0, 2000
    a, b = posterior_gamma(k, t, alpha, beta)
    @test a == 1
    @test b == 2001
    @test post_mean(a, b) == 1//2001
    @test post_var(a, b) == 1//2001^2

    # credibility 形: z=t/(β+t), 事後平均 = z(k/t) + (1-z)(α/β)。k=0 では prior への縮小。
    z = credibility_z(t, beta)
    @test z == 2000//2001
    @test prior_mean(alpha, beta) == 1
    cred_mean = z*(k//t) + (1-z)*prior_mean(alpha, beta)
    @test cred_mean == post_mean(a, b)
    @test cred_mean == 1//2001

    # ヒットあり k=3, t=100: 事後 Gamma(4,101), 平均 4/101。
    k2, t2 = 3, 100
    a2, b2 = posterior_gamma(k2, t2, alpha, beta)
    @test a2 == 4
    @test b2 == 101
    @test post_mean(a2, b2) == 4//101
    z2 = credibility_z(t2, beta)
    @test z2 == 100//101
    cred2 = z2*(k2//t2) + (1-z2)*prior_mean(alpha, beta)
    @test cred2 == 4//101

    # ゼロヒットでも率は 0 に潰れない (MLE k/t=0 に対し事前が正の床)。
    @test post_mean(a, b) > 0
    # 露出 t が増えると z→1、データ k/t へ重みが寄り事前縮小は減る。
    @test credibility_z(2000, beta) > credibility_z(100, beta)
    @test credibility_z(100, beta) > credibility_z(1, beta)

    # 事前強度 β が大きいほど縮小 (z 小)。Beta-Binomial の擬似カウント a+b に対応。
    @test credibility_z(100, 1) > credibility_z(100, 10)

    @printf("Gamma-Poisson: zero hits t=2000 -> posterior Gamma(%s,%s) mean=%s (not 0), z=%s; k=3,t=100 -> Gamma(4,101) mean=%s = z*3/100+(1-z)*1\n",
            string(a), string(b), string(post_mean(a,b)), string(z), string(post_mean(a2,b2)))
end
