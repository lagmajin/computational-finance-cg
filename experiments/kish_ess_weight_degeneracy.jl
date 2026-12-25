# julia --startup-file=no experiments/kish_ess_weight_degeneracy.jl
# Kish の有効サンプルサイズ ESS = (Σw)^2 / Σw^2 と重み退化の exact core。
# 金融のリスク寄与/ポートフォリオ集中（HHI）・IS の重み退化診断と同じ構造で、
# レンダリングの MIS/パストレーシング重み（firefly/outlier）に「見かけの n 本が実質何本か」を与える。
# SNIS/自己正規化 IS（notes の SNIS バイアス O(1/n)）では重みのばらつきが分散を膨らませる。
# entropic_risk_esscher_dro.jl の Esscher tilt が特定状態へ質量を寄せると ESS が落ちる、という接続も確認する。
using Test, Printf

kish_ess(weights) = (sum(weights)^2) / sum(w.^2 for w in weights)
normalized_weights(weights) = begin
    s = sum(weights)
    [w / s for w in weights]
end

# 離散分布上の正規化重みの分散: Var(w_tilde) = (1/n)Σ(w_i - 1/n)^2。
# ESS = n / (1 + n^2 Var(w_tilde)) = 1 / Σ w_tilde_i^2 なので、Var(w_tilde) が大きいほど ESS が落ちる。
function ess_from_normalized(wtilde)
    @test isapprox(sum(wtilde), 1.0; atol=1e-12)
    return 1 / sum(x^2 for x in wtilde)
end

# HHI (Herfindahl-Hirschman) = Σ w_tilde_i^2 = 1/ESS_n, ESS_n = ESS/n ∈ [1/n,1]。
hhi(wtilde) = sum(x^2 for x in wtilde)

@testset "Kish ESS and weight degeneracy for IS/MIS" begin
    # 1) 一様重み: ESS=n, HHI=1/n。
    n = 8
    w_uniform = ones(n)
    @test isapprox(kish_ess(w_uniform), n; atol=1e-12)
    wt = normalized_weights(w_uniform)
    @test all(isapprox.(wt, 1 / n; atol=1e-12))
    @test isapprox(hhi(wt), 1 / n; atol=1e-12)
    @test isapprox(ess_from_normalized(wt), n; atol=1e-12)

    # 2) 1 本が支配（firefly）: ESS -> 1。
    w_firefly = [1.0, 1.0, 1.0, 1.0, 100.0]
    @test isapprox(kish_ess(w_firefly), (104.0^2) / (1 + 1 + 1 + 1 + 10000); atol=1e-10)
    @test kish_ess(w_firefly) < 1.2
    @test kish_ess(w_firefly) > 1.0
    wt_f = normalized_weights(w_firefly)
    @test isapprox(ess_from_normalized(wt_f), kish_ess(w_firefly); atol=1e-10)

    # 3) k 本だけ非ゼロで等しい: ESS=k。
    w_sparse = [0.0, 0.0, 5.0, 5.0, 5.0]
    @test isapprox(kish_ess(w_sparse), 3.0; atol=1e-12)

    # 4) ESS の範囲: 1 <= ESS <= n（正の重み）。
    for w in ([1.0, 2.0, 3.0, 4.0], [10.0, 0.1, 0.1, 0.1], [3.0, 3.0, 3.0])
        e = kish_ess(w)
        @test e >= 1.0 - 1e-12
        @test e <= length(w) + 1e-12
    end

    # 5) 分散膨張の見積り: 正規化重みのばらつきが ESS を決める。
    #    w_tilde_i = 1/n + δ_i, Σδ_i=0, Var_w(δ)= (1/n)Σδ_i^2。
    #    Σ w_tilde_i^2 = 1/n + n*Var_w(δ) なので ESS = n/(1 + n^2*Var_w(δ))。
    w = [0.5, 1.5, 0.2, 1.8] # sum=4, n=4
    wt2 = normalized_weights(w)
    n2 = length(w)
    ess2 = ess_from_normalized(wt2)
    var_delta = sum((x - 1 / n2)^2 for x in wt2) / n2
    @test isapprox(sum(x^2 for x in wt2), 1 / n2 + n2 * var_delta; atol=1e-12)
    @test isapprox(ess2, n2 / (1 + n2^2 * var_delta); atol=1e-10)

    # 6) Esscher tilt は裾へ質量を寄せるが、ESS(=1/Σq_i^2) が必ず下がるとは限らない。
    #    元の p がすでに 0.97 に集中している場合、適度な tilt は分布を平らにして ESS を上げ得る。
    p = [0.97, 0.02, 0.01]
    L = [0.0, 1.0, 10.0]
    theta = 0.5
    q = [p[i] * exp(theta * L[i]) for i in eachindex(p)]
    q = q ./ sum(q)
    ess_p = 1 / sum(p[i]^2 for i in eachindex(p))
    ess_q = 1 / sum(q[i]^2 for i in eachindex(q))
    @test ess_p > 1.0
    @test ess_q > 1.0
    @test ess_q > ess_p   # この例では tilt が集中を緩和し ESS が増える

    # 一方、もともと平坦な分布を裾へ tilt すると ESS は下がる（退化）。
    p2 = [1 / 3, 1 / 3, 1 / 3]
    q2 = [p2[i] * exp(theta * L[i]) for i in eachindex(p2)]
    q2 = q2 ./ sum(q2)
    ess_p2 = 1 / sum(x^2 for x in p2)
    ess_q2 = 1 / sum(x^2 for x in q2)
    @test isapprox(ess_p2, 3.0; atol=1e-12)
    @test ess_q2 < ess_p2

    # IS 重み w_i=q_i/p_i の母集団 Kish ESS: (E_p[w])^2/E_p[w^2] = 1/Σ (q_i^2/p_i)。
    # p から q を狙う IS では、提案 p が q の裾を薄く持つほど退化する。
    ess_is_population = 1 / sum(p[i] * (q[i] / p[i])^2 for i in eachindex(p))  # = 1/Σ q_i^2/p_i
    @test ess_is_population < ess_q
    @test ess_is_population > 0.0

    @printf("Kish ESS: uniform n=%d -> %.1f; firefly -> %.3f; sparse(3/5) -> %.1f; HHI(uniform)=%.4f; concentrated p ESS=%.3f -> tilted q ESS=%.3f (flattened); flat p2 ESS=%.1f -> tilted q2 ESS=%.3f (degenerated); IS-weight ESS(pop)=%.3f\n",
            n, kish_ess(w_uniform), kish_ess(w_firefly), kish_ess(w_sparse), hhi(wt), ess_p, ess_q, ess_p2, ess_q2, ess_is_population)
end
