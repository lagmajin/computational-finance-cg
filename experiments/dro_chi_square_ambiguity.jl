# julia --startup-file=no experiments/dro_chi_square_ambiguity.jl
# 分布ロバスト最適化 (DRO) の exact core: カイ二乗 (phi-divergence) 曖昧さ集合上の最悪ケース期待値。
# 金融ではモデル誤差/推定誤差に対するロバストな価格・リスク・配分 (Hansen-Sargent 乗数選好、
# φ-divergence DRO, robust portfolio) として、名目分布の周りの曖昧さ集合で最悪ケース期待コストを最小化する。
# CG の適応パイロット・ゼロヒット・短履歴では名目推定 (標本分散/ヒット率) が脆く、
# nominal 配分は過信する。DRO は「名目平均 + 不確かさ罰則 sqrt(ρ Var_p(L))」の形で
# tail_risk_floor/hoeffding_sample_complexity の保守的上限、credibility/Beta-Binomial の縮小、
# cvar_coherent_subadditivity の最悪ケース感度を一つのロバスト目的で接続する。
using Test, Printf

# 名目分布 p (確率ベクトル) 上の期待値・分散。
expectation(p, L) = sum(p[i] * L[i] for i in eachindex(p))
variance(p, L) = begin
    mu = expectation(p, L)
    sum(p[i] * (L[i] - mu)^2 for i in eachindex(p))
end

# カイ二乗距離 chi2(q||p) = sum (q_i-p_i)^2 / p_i。
chi2_distance(q, p) = sum((q[i] - p[i])^2 // p[i] for i in eachindex(p))

# 最悪ケース期待値 (線形損失、カイ二乗球): sup_{q>=0,sum q=1,chi2(q||p)<=ρ} E_q[L]
# = E_p[L] + sqrt(ρ * Var_p(L))  （球が単体内部に収まる範囲; ここでは厳密 Rational で構成）
function dro_chi2_worst_mean(p, L, rho)
    mu = expectation(p, L)
    v = variance(p, L)
    return mu, v, mu + sqrt(Float64(rho) * Float64(v))
end

# 閉形式の最悪ケース分布 q* = p + t * p .* (L .- mu),  t = sqrt(ρ/Var_p(L))。
function dro_chi2_worst_dist(p, L, rho)
    mu = expectation(p, L)
    v = variance(p, L)
    t = sqrt(Float64(rho) / Float64(v))
    q = [Float64(p[i]) + t * Float64(p[i]) * (Float64(L[i]) - Float64(mu)) for i in eachindex(p)]
    return q, t
end

@testset "Chi-square DRO worst-case expectation (distributional robustness)" begin
    # 1) exact Rational toy: p=(1/4,1/4,1/2), L=(0,2,1), mu=1, Var=1/2, rho=1/8.
    p = Rational{Int}[1//4, 1//4, 1//2]
    L = Rational{Int}[0//1, 2//1, 1//1]
    rho = 1//8
    mu = expectation(p, L)
    v = variance(p, L)
    @test mu == 1//1
    @test v == 1//2

    # 閉形式: t = sqrt(ρ/v)=sqrt(1/4)=1/2, q* = p + t*p*(L-mu) = (1/8, 3/8, 1/2)。
    t_exact = 1//2
    qstar = [p[i] + t_exact * p[i] * (L[i] - mu) for i in eachindex(p)]
    @test qstar == Rational{Int}[1//8, 3//8, 1//2]
    @test sum(qstar) == 1//1
    @test all(qstar .>= 0)
    @test chi2_distance(qstar, p) == rho                 # 球面上 (active)
    @test expectation(qstar, L) == 5//4                  # = 1 + 1/4

    # mean-variance 罰則形と一致: mu + sqrt(ρ*Var) = 1 + sqrt(1/16) = 5/4。
    mu_f, v_f, worst_f = dro_chi2_worst_mean(p, L, rho)
    @test mu_f == mu
    @test v_f == v
    @test isapprox(worst_f, 5/4; atol=1e-12)
    @test isapprox(worst_f, Float64(expectation(qstar, L)); atol=1e-12)

    # 2) 球内の任意の feasible q は worst-case 以下 (小格子で検証)。
    #    q = p + d, sum d=0, q>=0, chi2<=rho。d3 = -d1-d2 で 2 自由度を格子探索。
    worst = Float64(expectation(qstar, L))
    max_seen = -Inf
    for d1 in -20:20, d2 in -20:20
        dd1 = d1 // 80
        dd2 = d2 // 80
        dd3 = -(dd1 + dd2)
        q = [p[1] + dd1, p[2] + dd2, p[3] + dd3]
        any(q .< 0) && continue
        chi2_distance(q, p) > rho && continue
        val = Float64(expectation(q, L))
        max_seen = max(max_seen, val)
        @test val <= worst + 1e-9
    end
    @test isapprox(max_seen, worst; atol=0.03)           # 格子が最悪ケース近傍を捉える

    # 3) 名目最適がロバスト最適に反転する (pilot 過信の最小モデル)。
    #    action A: nominal cost 1, var 2 (低コストだが不確実/pilot が薄い)
    #    action B: nominal cost 1.2, var 0 (高めだが確実)  rho=1/2
    p2 = Rational{Int}[1//2, 1//2]
    LA = Rational{Int}[0//1, 2//1]    # mean 1, var 1  (scaled)
    LB = Rational{Int}[6//5, 6//5]    # mean 6/5, var 0
    @test expectation(p2, LA) == 1//1
    @test variance(p2, LA) == 1//1
    @test expectation(p2, LB) == 6//5
    @test variance(p2, LB) == 0//1
    rho2 = 1//2
    # nominal: A が良い (1 < 1.2)。DRO: A は 1+sqrt(0.5*1)=1.707, B は 1.2。
    _, _, worstA = dro_chi2_worst_mean(p2, LA, rho2)
    _, _, worstB = dro_chi2_worst_mean(p2, LB, rho2)
    @test expectation(p2, LA) < expectation(p2, LB)      # nominal prefers A
    @test isapprox(worstA, 1 + sqrt(0.5); atol=1e-12)
    @test isapprox(worstB, 1.2; atol=1e-12)
    @test worstB < worstA                                 # DRO prefers B (robust)

    # 4) rho=0 で名目に一致、rho 増大で罰則が増える (保守度の単調性)。
    _, _, w0 = dro_chi2_worst_mean(p, L, 0//1)
    _, _, w1 = dro_chi2_worst_mean(p, L, 1//8)
    _, _, w2 = dro_chi2_worst_mean(p, L, 1//2)
    @test isapprox(w0, 1.0; atol=1e-12)
    @test w0 < w1 < w2

    @printf("Chi2-DRO: nominal mean=%s var=%s rho=%s -> worst mean=%s (q*=%s chi2=%s); nominal prefers A(mean 1,var 1) but DRO(rho=0.5) prefers B(mean 1.2,var 0): worstA=%.4f worstB=%.4f\n",
            string(mu), string(v), string(rho), string(expectation(qstar, L)),
            string(qstar), string(chi2_distance(qstar, p)), worstA, worstB)
end
