# julia --startup-file=no experiments/is_ess_identity.jl
# IS 重みの有効試行数 (Kish ESS) と分散の exact 恒等式。
# K 出口 IS (ce_multiexit_mixture.jl): a_k=p_k f_k, mu=sum a, 混合 q,
# 出口 k の重み W=a_k/q_k は確率 q_k で出現する。
using Test, Printf

ess_fraction(a, q) = sum(a)^2 / sum(a[k]^2/q[k] for k in eachindex(a))
is_var(a, q) = sum(a[k]^2/q[k] for k in eachindex(a)) - sum(a)^2

@testset "IS variance equals mu^2 (N/ESS - 1)" begin
    a = (9//10, 1//20, 1//20)
    K = length(a)
    mu = sum(a)
    uniform = ntuple(_ -> 1//K, K)
    qstar = a ./ mu

    # 一様混合: E[W^2]=489/200, Var=289/200, ESS 割合 200/489。
    e2 = sum(a[k]^2/uniform[k] for k in 1:K)
    @test e2 == 489//200
    @test is_var(a, uniform) == 289//200
    f = ess_fraction(a, uniform)
    @test f == 200//489
    # Var = mu^2 (1/f - 1)。
    @test is_var(a, uniform) == mu^2 * (1/f - 1)

    # 最適混合 q*=a/mu では全重み mu, ESS=N (f=1), 分散 0。
    @test ess_fraction(a, qstar) == 1
    @test is_var(a, qstar) == 0

    # どの q でも ESS 割合は 0<f<=1 で、分散と逆単調。
    over = (98//100, 1//100, 1//100)
    fo = ess_fraction(a, over)
    @test 0 < fo < 1
    @test is_var(a, over) == mu^2*(1/fo - 1)
    @test fo < ess_fraction(a, qstar)

    @printf("uniform ESS/N=%s (Var=%s); q* ESS/N=1 (Var=0); over q ESS/N=%.4f\n",
            string(f), string(is_var(a, uniform)), Float64(fo))
end
