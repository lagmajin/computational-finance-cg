# julia --startup-file=no experiments/ce_multiexit_mixture.jl
# クロスエントロピー/適応 IS の K 出口・多セル混合 (CausticProposal 8192 セル向け)。
# 2 出口 core (ce_mixture_update.jl) の一般化。出口 k の事前 p_k, 寄与 f_k,
# a_k = p_k f_k, mu = sum a_k。混合 q_k > 0, sum q = 1。
# 決定論的出口 k の IS 推定量は a_k/q_k。平均は全 q で mu に不偏。
using Test, Printf

is_mean(q, a) = sum(q[k] * (a[k]/q[k]) for k in eachindex(a))
is_var(q, a) = sum(q[k] * (a[k]/q[k])^2 for k in eachindex(a)) - sum(a)^2
optimal_q(a) = a ./ sum(a)

@testset "K-exit zero-variance mixture and CE mass update" begin
    # 3 出口: 開口 (大質量) + 2 つのコースティクス/セル (小質量)。
    a = (9//10, 1//20, 1//20)
    K = length(a)
    mu = sum(a)
    @test mu == 1

    qstar = optimal_q(a)
    @test qstar == (9//10, 1//20, 1//20)

    uniform = ntuple(_ -> 1//K, K)
    # 不偏性: 一様混合でも最適混合でも平均は mu。
    @test is_mean(uniform, a) == mu
    @test is_mean(qstar, a) == mu

    # 一様混合の分散 = 3*sum(a^2) - mu^2 = 289/200。
    @test is_var(uniform, a) == 289//200
    # 最適混合では全出口の IS 重みが mu にそろい分散 0。
    @test is_var(qstar, a) == 0
    for k in 1:K
        @test a[k]/qstar[k] == mu
    end

    # どの出口も飢餓させない (q_k > 0) 限り不偏。過集中は小出口の重みを爆発させる。
    over = (98//100, 1//100, 1//100)
    @test is_mean(over, a) == mu
    @test is_var(over, a) > is_var(qstar, a)

    # CE 質量更新の期待ターゲット: q_new,k = a_k / sum a = q*_k。
    # 現在の混合 q0 の N 本で E[n_k (a_k/q0_k)] = N a_k。
    N = 400000
    q0 = uniform
    for k in 1:K
        @test N*a[k] / (N*sum(a)) == qstar[k]
    end

    @printf("K=%d mu=%s uniform var=%.4f q* var=%g; all IS weights = mu\n",
            K, string(mu), Float64(is_var(uniform, a)), Float64(is_var(qstar, a)))
end
