# julia --startup-file=no experiments/cantelli_one_sided_bound.jl
# Cantelli（片側 Chebyshev）不等式の exact core。
# 金融の片側損失上限・下振れ確率と同じ構造で、CG の「誤差が平均より悪い側にどれだけ出るか」
# （深レベル過小評価、分散見積りの下振れ）を分散だけから片側に抑える。
# Hoeffding/Bernstein は有界を要し、Paley-Zygmund は下限。Cantelli は「非有界でも分散有限なら
# 片側だけは Chebyshev(両側) の半分の強さ」で上界を与える（符号付き/非対称寄与に自然）。
using Test, Printf

# Cantelli: P(X - E[X] >= t) <= Var(X) / (Var(X) + t^2), t > 0
cantelli_upper(varX, t) = varX / (varX + t^2)
# 両側 Chebyshev: P(|X-E[X]| >= t) <= Var(X) / t^2
chebyshev_two_sided(varX, t) = varX / t^2

expectation(z, p) = sum(p[i] * z[i] for i in eachindex(z))
variance(z, p) = begin
    mu = expectation(z, p)
    sum(p[i] * (z[i] - mu)^2 for i in eachindex(z))
end
prob_ge(z, p, thr) = sum(p[i] for i in eachindex(z) if z[i] >= thr)

@testset "Cantelli one-sided bound vs two-sided Chebyshev" begin
    # 1) 非対称 firefly: 平均近辺が多く、右に稀な大外れ値。
    z = [0.0, 1.0, 10.0]
    p = [0.2, 0.75, 0.05]
    mu = expectation(z, p)
    varX = variance(z, p)
    @test isapprox(mu, 1.25; atol=1e-12)

    for t in [0.5, 1.0, 2.0, 5.0, 8.0]
        actual = prob_ge(z, p, mu + t - 1e-12) # P(X >= mu+t)
        c = cantelli_upper(varX, t)
        ch = chebyshev_two_sided(varX, t)
        @test actual <= c + 1e-12
        @test c <= ch + 1e-12 || ch > 1.0 - 1e-12 # Cantelli は両側より強い（または Chebyshev が無情報）
        # Cantelli は確率上限として 1 を超えない形
        @test c <= 1.0
    end

    # 2) ちょうどタイトになる2点分布（Cantelli の等号ケース）。
    #    P(X = mu + t) = v/(v+t^2), P(X = mu - v/t) = t^2/(v+t^2)
    t = 2.0
    v = 4.0
    p_hi = v / (v + t^2)      # 0.5
    p_lo = t^2 / (v + t^2)    # 0.5
    mu2 = 0.0
    z2 = [mu2 - v / t, mu2 + t] # [-2, 2]
    p2 = [p_lo, p_hi]
    @test isapprox(expectation(z2, p2), mu2; atol=1e-12)
    @test isapprox(variance(z2, p2), v; atol=1e-12)
    @test isapprox(prob_ge(z2, p2, mu2 + t), p_hi; atol=1e-12)
    @test isapprox(cantelli_upper(v, t), p_hi; atol=1e-12) # 等号

    # 3) 左右非対称: Cantelli を左尾にも適用（-X に対して）。
    #    P(mu - X >= t) = P(X <= mu-t) <= Var/(Var+t^2)
    for t in [0.5, 1.0, 2.0]
        actual_left = sum((z[i] <= mu - t + 1e-12) ? p[i] : 0.0 for i in eachindex(z))
        @test actual_left <= cantelli_upper(varX, t) + 1e-12
    end

    # 4) Hoeffding/Bernstein が使えない非有界っぽい大レンジでも分散だけで効く例。
    z3 = [-1.0, 0.0, 50.0]
    p3 = [0.49, 0.49, 0.02]
    mu3 = expectation(z3, p3)
    var3 = variance(z3, p3)
    t3 = 10.0
    @test prob_ge(z3, p3, mu3 + t3 - 1e-12) <= cantelli_upper(var3, t3) + 1e-12
    @test cantelli_upper(var3, t3) < 1.0

    # 5) 単調性: t が大きいほど上限は小さく、分散が大きいほど緩い。
    @test cantelli_upper(1.0, 1.0) > cantelli_upper(1.0, 2.0)
    @test cantelli_upper(4.0, 2.0) > cantelli_upper(1.0, 2.0)

    @printf("Cantelli: firefly mu=%.2f var=%.3f t=2 -> P(X>=mu+t)=%.4f <= Cantelli %.4f <= Chebyshev %.4f; tight 2pt equality %.4f==%.4f; heavy-range t=10 Cantelli=%.4f\n",
            mu, varX, prob_ge(z, p, mu + 2 - 1e-12), cantelli_upper(varX, 2.0), chebyshev_two_sided(varX, 2.0),
            prob_ge(z2, p2, mu2 + t), cantelli_upper(v, t), cantelli_upper(var3, t3))
end
