# julia --startup-file=no experiments/kelly_ce_kl_optimum.jl
# Kelly/log 最適 IS 混合 = クロスエントロピー/KL 最適 (Gibbs 不等式)。
# K 出口 IS (ce_multiexit/is_ess 研究): a_k=p_k f_k, mu=sum a, 混合 q, 重み a_k/q_k。
# 対数成長 E_q[log W] = sum q_k log(a_k/q_k) は q*=a/mu で最大。
using Test, Printf

log_growth(q, a) = sum(q[k] * log(a[k]/q[k]) for k in eachindex(a))
kl_div(q, r) = sum(q[k] * log(q[k]/r[k]) for k in eachindex(a))

@testset "Kelly log-optimal mixture is the cross-entropy/KL optimum" begin
    a = (9//10, 1//20, 1//20)
    af = Float64.(a)
    mu = sum(af)
    qstar = a ./ sum(a)
    @test qstar == (9//10, 1//20, 1//20)
    qf = Float64.(qstar)
    uniform = (1/3, 1/3, 1/3)
    over = (0.98, 0.01, 0.01)

    # Gibbs 恒等式: E log W = log mu - D(q || q*)。mu=1 では E log W = -KL。
    for q in (uniform, qf, over)
        g = log_growth(q, af)
        d = kl_div(q, qf)
        @test isapprox(g, log(mu) - d; atol=1e-10)
        @test d >= -1e-12
    end

    # q* で KL=0, 対数成長は最大 (log mu = 0)。
    @test isapprox(kl_div(qf, qf), 0.0; atol=1e-12)
    @test isapprox(log_growth(qf, af), log(mu); atol=1e-12)
    @test log_growth(qf, af) >= log_growth(uniform, af)
    @test log_growth(qf, af) >= log_growth(over, af)

    # 一様混合のギャップ D(uniform||q*) = -E_uniform log W ≈ 0.9337。
    @test isapprox(-log_growth(uniform, af), kl_div(uniform, qf); atol=1e-10)
    @test isapprox(kl_div(uniform, qf), 0.9337; atol=5e-3)

    @printf("E log W: uniform=%.4f over=%.4f q*=%.4f; KL(q||q*) q*=0\n",
            log_growth(uniform, af), log_growth(over, af), log_growth(qf, af))
end
