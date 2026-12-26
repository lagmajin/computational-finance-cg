# julia --startup-file=no experiments/chernoff_kl_bernoulli.jl
# Chernoff / Cramér (Sanov) bound for Bernoulli: KL rate function gives the tight large-deviation exponent.
# 金融のレアイベント確率・信用損失裾と同じ構造で、CG の深レベル hit 率推定に対し
# Hoeffding（幅だけ）よりタイトな指数を与える。Bernstein が Var+bounded を使うのに対し、
# Chernoff は分布形（Bernoulli KL）を使い、固定 p には最良の指数率になる。
using Test, Printf

kl_bernoulli(q, p) = q * log(q / p) + (1 - q) * log((1 - q) / (1 - p))

# Chernoff upper tail: P(mean >= q) <= exp(-n * KL(q||p)) for q >= p.
chernoff_upper(n, q, p) = exp(-n * kl_bernoulli(q, p))
# Lower tail: P(mean <= q) <= exp(-n * KL(q||p)) for q <= p.
chernoff_lower(n, q, p) = exp(-n * kl_bernoulli(q, p))

hoeffding_one(n, eps) = exp(-2 * n * eps^2)

function logfactorial(x)
    r = 0.0
    for i in 2:x
        r += log(i)
    end
    return r
end

function logbinom(n, k)
    return logfactorial(n) - logfactorial(k) - logfactorial(n - k)
end

function binom_pmf(n, k, p)
    k < 0 || k > n && return 0.0
    logp = logbinom(n, k) + k * log(p) + (n - k) * log1p(-p)
    return exp(logp)
end
binom_tail_ge(n, p, k) = sum(binom_pmf(n, j, p) for j in k:n)
binom_tail_le(n, p, k) = sum(binom_pmf(n, j, p) for j in 0:k)

@testset "Chernoff KL Bernoulli bound beats Hoeffding for rare hits" begin
    # 1) Rare-hit regime: p=0.01, n=200, threshold q=0.05 (k>=10).
    p = 0.01
    q = 0.05
    n = 200
    exact = binom_tail_ge(n, p, 10)
    ch = chernoff_upper(n, q, p)
    ho = hoeffding_one(n, q - p) # eps=0.04
    @test exact <= ch + 1e-12
    @test ch < ho
    @test ho > 0.5
    @test ch < 0.01
    @test exact < 1e-4

    # KL rate value: KL(0.05||0.01)
    rate = kl_bernoulli(q, p)
    @test isapprox(rate, 0.05 * log(0.05 / 0.01) + 0.95 * log(0.95 / 0.99); atol=1e-12)
    @test isapprox(ch, exp(-n * rate); atol=1e-12)

    # 2) Symmetric case p=0.5: Chernoff is tighter than Hoeffding (KL exponent larger).
    p2 = 0.5
    q2 = 0.8
    n2 = 10
    exact2 = binom_tail_ge(n2, p2, 8)
    ch2 = chernoff_upper(n2, q2, p2)
    ho2 = hoeffding_one(n2, q2 - p2)
    @test exact2 <= ch2 + 1e-12
    @test kl_bernoulli(q2, p2) > 2 * (q2 - p2)^2
    @test ch2 < ho2

    # 3) Lower tail: P(mean <= 0.0) for p=0.01,n=200 is exact miss (1-p)^n.
    miss = binom_tail_le(n, p, 0)
    @test isapprox(miss, (1 - p)^n; atol=1e-12)
    # Chernoff lower tail at q -> 0 gives KL(0||p) = -log(1-p).
    @test isapprox(kl_bernoulli(1e-12, p), -log(1 - p); atol=1e-8)
    ch_miss = exp(-n * (-log(1 - p)))
    @test isapprox(ch_miss, (1 - p)^n; atol=1e-10)
    @test miss <= ch_miss + 1e-12

    # 4) Monotonicity: farther threshold => smaller bound.
    @test chernoff_upper(200, 0.05, 0.01) < chernoff_upper(200, 0.03, 0.01)
    @test chernoff_upper(200, 0.05, 0.01) < chernoff_upper(100, 0.05, 0.01)

    @printf("Chernoff/KL: p=%.2f n=%d q=%.2f exact=%.6g chernoff=%.6g hoeffding=%.4f; KL=%.5f; miss exact=(1-p)^n=%.4f chernoff=%.4f\n",
            p, n, q, exact, ch, ho, rate, miss, ch_miss)
end
