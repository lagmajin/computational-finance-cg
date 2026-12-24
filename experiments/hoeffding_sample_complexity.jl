# julia --startup-file=no experiments/hoeffding_sample_complexity.jl
# 有界 MC 推定量の標本複雑度: Hoeffding/Cantelli/Chebyshev の exact 比較。
# tail_risk_floor (miss 確率) や mlmc_pilot_zeros (零ヒット判定) を
# 「何本あれば誤差<=eps を保証できるか」の非漸近な枠に置く。
using Test, Printf

binom_pmf(n, p, k) = binomial(n, k) * p^k * (1-p)^(n-k)
binom_tail_ge(n, p, k) = sum(binom_pmf(n, p, j) for j in k:n)

hoeffding_one(n, eps, range) = exp(-2*n*eps^2 / range^2)
hoeffding_two(n, eps, range) = 2*hoeffding_one(n, eps, range)
cantelli(var_mean, eps) = var_mean / (var_mean + eps^2)   # one-sided, Var(mean)=sigma^2/n
chebyshev(var_mean, eps) = var_mean / eps^2               # two-sided

@testset "Bounded concentration: Hoeffding vs variance-aware bounds" begin
    # Case 1: balanced Bernoulli p=0.5, n=10, eps=0.3 (range 1).
    n = 10; p = 1//2; eps = 0.3
    var_mean = p*(1-p) / n                               # 0.025
    exact = binom_tail_ge(n, 0.5, 8)                     # P(mean >= 0.8) = P(k>=8)
    @test exact ≈ 7/128
    @test exact < hoeffding_one(n, eps, 1.0)             # Hoeffding is a valid upper bound
    @test cantelli(Float64(var_mean), eps) ≈ 5/23 atol=1e-12
    @test chebyshev(Float64(var_mean), eps) ≈ 5/18 atol=1e-12
    # この例では分散既知なら Cantelli が Hoeffding よりタイト。
    @test cantelli(Float64(var_mean), eps) < hoeffding_one(n, eps, 1.0)
    @test hoeffding_one(n, eps, 1.0) < chebyshev(Float64(var_mean), eps)

    # Case 2: rare-hit Bernoulli p=0.01, n=200, eps=0.04 (range 1).
    # tail_risk_floor / pilot zero-hit regime: 分散 p(1-p) が小さいので
    # 分散認識 bound は Hoeffding (range のみ) より桁違いにタイト。
    n2 = 200; p2 = 0.01; eps2 = 0.04
    var_mean2 = p2*(1-p2)/n2
    exact2 = binom_tail_ge(n2, p2, 10)                   # P(mean >= 0.05)
    @test exact2 < 1e-4
    @test exact2 < cantelli(var_mean2, eps2)
    @test cantelli(var_mean2, eps2) < chebyshev(var_mean2, eps2)
    @test chebyshev(var_mean2, eps2) < hoeffding_one(n2, eps2, 1.0)
    @test hoeffding_one(n2, eps2, 1.0) > 0.5             # range-only bound is loose here
    @test isapprox(cantelli(var_mean2, eps2), 99/3299; atol=1e-12)
    @test isapprox(chebyshev(var_mean2, eps2), 99/3200; atol=1e-12)

    # 標本複雑度 (one-sided Hoeffding): n >= log(1/delta) * range^2 / (2*eps^2).
    delta = 0.05; eps3 = 0.1; range = 1.0
    n_one = log(1/delta) * range^2 / (2*eps3^2)
    n_two = log(2/delta) * range^2 / (2*eps3^2)
    @test 149 < n_one < 150
    @test 184 < n_two < 185
    @test hoeffding_one(ceil(Int, n_one), eps3, range) <= delta + 1e-12
    @test hoeffding_two(ceil(Int, n_two), eps3, range) <= delta + 1e-12

    @printf("p=0.5 n=10 eps=0.3: exact=%.5f hoeff1=%.5f cantelli=%.5f\n", Float64(exact), hoeffding_one(n,eps,1.0), cantelli(Float64(var_mean),eps))
    @printf("p=0.01 n=200 eps=0.04: exact=%.6g hoeff1=%.4f cheb=%.5f cantelli=%.5f\n", exact2, hoeffding_one(n2,eps2,1.0), chebyshev(var_mean2,eps2), cantelli(var_mean2,eps2))
end
