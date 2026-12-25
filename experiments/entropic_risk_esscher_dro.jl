# julia --startup-file=no experiments/entropic_risk_esscher_dro.jl
# エントロピー的リスク尺度 (entropic risk / exponential utility) と Esscher tilt、
# KL 罰則 DRO（乗数選好）の双対の exact core。
# 金融では指数効用の確実性等価・Esscher 価格変換・Hansen-Sargent 乗数ロバスト制御として、
# 「平均 + テール罰則」を滑らかに表す。CG では firefly/ゼロヒット外れ値 (0.725) のような
# 重い裾損失に対し、mean だけでなくリスク感度 θ で配分を歪める目的になる。
# chi-square DRO (dro_chi_square_ambiguity.jl) が mean + sqrt(ρ Var) の L2 的罰則を与えたのに対し、
# KL/entropic は mean + (θ/2)Var + ... の指数効用/KL 幾何で、同じ「名目過信の罰則」を別の divergence で与える。
# cvar_coherent_subadditivity.jl の ES/CVaR（尾の条件付き平均）とも接続する。
using Test, Printf

# エントロピー的リスク: ER_θ(L) = (1/θ) log E_p[exp(θ L)], θ>0。θ->0 で E_p[L]。
function entropic_risk(p, L, theta)
    @assert theta > 0
    z = sum(p[i] * exp(theta * L[i]) for i in eachindex(p))
    return log(z) / theta
end

expectation(p, L) = sum(p[i] * L[i] for i in eachindex(p))
variance(p, L) = begin
    mu = expectation(p, L)
    sum(p[i] * (L[i] - mu)^2 for i in eachindex(p))
end

# Esscher tilt (指数傾斜): q*_i ∝ p_i exp(θ L_i)。KL-DRO の worst-case 分布。
function esscher_tilt(p, L, theta)
    weights = [p[i] * exp(theta * L[i]) for i in eachindex(p)]
    z = sum(weights)
    return weights ./ z, z
end

kl_divergence(q, p) = sum(q[i] * log(q[i] / p[i]) for i in eachindex(p))

# KL 罰則付き worst-case 目的（双対側）: E_q[L] - (1/θ) KL(q||p)
function kl_penalized_objective(q, p, L, theta)
    return expectation(q, L) - kl_divergence(q, p) / theta
end

@testset "Entropic risk, Esscher tilt, and KL-DRO duality" begin
    # 離散損失分布（深いレベルの寄与の toy: 多くは 0、まれに大きい外れ値）
    p = [0.97, 0.02, 0.01]
    L = [0.0, 1.0, 10.0]   # rare large loss = firefly/outlier
    mu = expectation(p, L)
    v = variance(p, L)
    @test isapprox(mu, 0.12; atol=1e-12)
    @test mu == sum(p .* L)

    # 1) Jensen: ER_θ(L) >= E[L]。θ->0 で平均に戻る。
    er_small = entropic_risk(p, L, 1e-4)
    er_mid = entropic_risk(p, L, 0.5)
    er_large = entropic_risk(p, L, 2.0)
    @test er_small >= mu - 1e-8
    @test isapprox(er_small, mu; atol=2e-4)         # 一次で平均
    @test er_mid > mu
    @test er_large > er_mid                           # θ に対して単調増加（よりリスク回避）
    @test er_large > mu

    # 小 θ 展開: ER_θ(L) = μ + (θ/2)Var_p(L) + O(θ^2) （十分小さい θ で成立）。
    # この分布は裾が重い (max=10, p=0.01) ので高次キュムラントが大きく、θ=0.5 では近似が外れる。
    t = 1e-4
    @test isapprox(entropic_risk(p, L, t), mu + (t / 2) * v; rtol=1e-3, atol=1e-8)
    # 単調性: θ を大きくするとテール罰則が増える
    @test entropic_risk(p, L, 1e-4) < entropic_risk(p, L, 0.01) < entropic_risk(p, L, 0.5)

    # 2) Esscher tilt は確率分布で、tail 状態に質量を移す。
    qstar, z = esscher_tilt(p, L, 0.5)
    @test isapprox(sum(qstar), 1.0; atol=1e-12)
    @test all(qstar .>= 0)
    @test qstar[3] > p[3]                             # 大損失状態の重みが増える
    @test qstar[1] < p[1]                             # ゼロ損失状態の重みが減る
    @test isapprox(z, sum(p[i] * exp(0.5 * L[i]) for i in eachindex(p)); atol=1e-12)

    # 3) KL 双対（Donsker-Varadhan / 乗数選好）:
    #    ER_θ(L) = sup_q {E_q[L] - (1/θ) KL(q||p)} = E_{q*}[L] - (1/θ) KL(q*||p)
    theta = 0.5
    er = entropic_risk(p, L, theta)
    dual_star = kl_penalized_objective(qstar, p, L, theta)
    @test isapprox(dual_star, er; atol=1e-10)

    # 任意の feasible q では dual 目的 <= ER_θ(L)（格子で検証）。粗い格子は上界側の検査が主目的。
    max_seen = -Inf
    for i in 0:40, j in 0:(40 - i)
        q1 = i / 40
        q2 = j / 40
        q3 = 1.0 - q1 - q2
        q3 < -1e-12 && continue
        q = [q1, q2, max(q3, 0.0)]
        q = q ./ sum(q)
        val = expectation(q, L) - sum(q[k] > 0 ? q[k] * log(q[k] / p[k]) : 0.0 for k in eachindex(p)) / theta
        max_seen = max(max_seen, val)
        @test val <= er + 1e-9
    end
    # q* は格子点ではないので「近い」ことだけ確認（上界性は全点で検査済み）
    @test max_seen > er - 0.05

    # 4) リスク感度の比較: ER は CVaR 的な tail 感度を滑らかに持つ。
    #    θ 大で最大損失 10 に近づく（ただし有限 θ では 10 未満）。
    er_huge = entropic_risk(p, L, 10.0)
    @test er_huge > er_large
    @test er_huge < maximum(L)
    @test isapprox(er_huge, maximum(L); atol=1.0)    # 大 θ で max-loss に近づく

    # 5) 分散ゼロなら全 θ で平均に一致（不確かさが無いので罰則ゼロ = DRO/credibility の極限）
    p_det = [0.3, 0.7]
    L_det = [2.0, 2.0]
    @test isapprox(entropic_risk(p_det, L_det, 0.1), 2.0; atol=1e-12)
    @test isapprox(entropic_risk(p_det, L_det, 5.0), 2.0; atol=1e-12)

    @printf("Entropic risk: mean=%.4f Var=%.4f; ER(theta=0.0001)=%.6f ER(0.5)=%.4f ER(2.0)=%.4f ER(10)=%.4f; theta=0.5 Esscher q*=[%.4f,%.4f,%.4f] (p3 %.2f->%.4f) dual=%.6f == ER; small-theta mean+theta/2*Var=%.6f\n",
            mu, v, er_small, er_mid, er_large, er_huge,
            qstar[1], qstar[2], qstar[3], p[3], qstar[3], dual_star, mu + (0.01 / 2) * v)
end
