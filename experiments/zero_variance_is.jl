# julia --startup-file=no experiments/zero_variance_is.jl
# Zero-variance importance sampling の exact core。
# 金融のレアイベントIS・CGのライトサンプリングで「理想提案分布は何か」を示す基準線。
# 目標 I = E_p[f] = sum_x p(x) f(x)。提案 q での IS 重み w(x)=p(x)/q(x)。
# 推定量 f(X)w(X) は E_q[f w]=I で不偏。非負 f では q*(x)=f(x)p(x)/I がゼロ分散。
# ただし q* は I 自体を含むので実装不能（自己参照）→ MIS/Kelly-CE/ESS で近似する。
using Test, Printf

is_mean(p, f, q) = sum(q[i] * (p[i] / q[i]) * f[i] for i in eachindex(p))
is_second_moment(p, f, q) = sum(q[i] * (p[i] * f[i] / q[i])^2 for i in eachindex(p))
is_var(p, f, q) = is_second_moment(p, f, q) - is_mean(p, f, q)^2

@testset "Zero-variance importance sampling (ideal proposal)" begin
    # 非負 f の例
    p = [0.7, 0.2, 0.1]
    f = [0.1, 1.0, 5.0]
    I = sum(p[i] * f[i] for i in eachindex(p))
    @test isapprox(I, 0.77; atol=1e-12)

    # naive MC (q=p)
    var_naive = is_var(p, f, p)
    @test isapprox(var_naive, sum(p[i] * f[i]^2 for i in eachindex(p)) - I^2; atol=1e-12)
    @test var_naive > 0

    # zero-variance proposal q* ∝ f*p
    qstar = [p[i] * f[i] / I for i in eachindex(p)]
    @test isapprox(sum(qstar), 1.0; atol=1e-12)
    @test all(qstar .>= 0)
    @test isapprox(is_mean(p, f, qstar), I; atol=1e-12)
    @test isapprox(is_var(p, f, qstar), 0.0; atol=1e-12)
    # estimator is constant
    for i in eachindex(p)
        @test isapprox(p[i] * f[i] / qstar[i], I; atol=1e-12)
    end

    # mismatch proposal is unbiased but has variance
    qbad = [1 / 3, 1 / 3, 1 / 3]
    @test isapprox(is_mean(p, f, qbad), I; atol=1e-12)
    @test is_var(p, f, qbad) > 0

    # A better-than-naive but not-perfect proposal reduces variance.
    qmid = [0.3, 0.3, 0.4] # shifts mass toward large contribution
    @test isapprox(is_mean(p, f, qmid), I; atol=1e-12)
    @test is_var(p, f, qmid) < var_naive
    @test is_var(p, f, qmid) > is_var(p, f, qstar)

    # signed case: zero-variance in general needs q ∝ |f|p and gives variance I_| - I^2 not 0 for sign-mixed f.
    p2 = [0.5, 0.5]
    f2 = [1.0, -1.0]
    I2 = sum(p2[i] * f2[i] for i in eachindex(p2))
    @test isapprox(I2, 0.0; atol=1e-12)
    Iabs = sum(p2[i] * abs(f2[i]) for i in eachindex(p2))
    qabs = [p2[i] * abs(f2[i]) / Iabs for i in eachindex(p2)]
    @test isapprox(is_mean(p2, f2, qabs), I2; atol=1e-12)
    # not zero variance because estimator is +Iabs or -Iabs
    @test isapprox(is_var(p2, f2, qabs), 1.0; atol=1e-12)

    @printf("Zero-var IS: I=%.4f naiveVar=%.6f midVar=%.6f q*Var=%.2e; signed f gives unbiased but nonzero var=%.2f under |f|p proposal\n",
            I, var_naive, is_var(p, f, qmid), is_var(p, f, qstar), is_var(p2, f2, qabs))
end
