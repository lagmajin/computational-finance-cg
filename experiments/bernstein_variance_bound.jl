# julia --startup-file=no experiments/bernstein_variance_bound.jl
# Bernstein 不等式の exact core: 分散も効く有界集中（Hoeffding より鋭い）。
# 金融の損失集中・信用ポートフォリオの裾評価と同じ構造で、CG の MLMC レベル平均や
# ヒット率推定の「必要サンプル数・信頼上限」を、分散が小さいときに Hoeffding より
# 大きく改善できることを示す。
# hoeffding_sample_complexity.jl が幅 (b-a) だけを使うのに対し、Bernstein は Var を使う:
#   P(Xbar-mu >= t) <= exp(-n t^2 / (2*Var + 2*M*t/3)),  |X-mu|<=M.
# 分散ゼロ hit (p 小) / 低分散レベルでは大幅にタイト。e-process/SPRT は逐次、これは固定 n。
using Test, Printf

# Hoeffding: P(|Xbar-mu|>=t) <= 2 exp(-2 n t^2 / R^2), R=b-a。
hoeffding_two_sided(n, R, t) = 2 * exp(-2 * n * t^2 / R^2)
hoeffding_n(R, t, alpha) = (R^2 / (2 * t^2)) * log(2 / alpha)

# Bernstein (one-sided upper tail, bounded by M): P(Xbar-mu>=t) <= exp(-n t^2/(2*Var + 2*M*t/3))
bernstein_one_sided(n, varX, M, t) = exp(-n * t^2 / (2 * varX + 2 * M * t / 3))
bernstein_two_sided(n, varX, M, t) = 2 * bernstein_one_sided(n, varX, M, t)

# 必要サンプル数（逆算）: n >= (2*Var/t^2 + 2*M/(3*t)) * log(1/alpha) （one-sided）
bernstein_n_one_sided(varX, M, t, alpha) = ((2 * varX) / t^2 + (2 * M) / (3 * t)) * log(1 / alpha)

@testset "Bernstein variance-aware concentration vs Hoeffding" begin
    # 1) 低分散 Bernoulli: p=0.01, X∈{0,1}, |X-mu|<=M=max(p,1-p)=0.99, Var=p(1-p)=0.0099。
    #    幅 R=1 なので Hoeffding は Var を見ない。Bernstein は Var で効く。
    p = 0.01
    varX = p * (1 - p)
    M = max(p, 1 - p)
    R = 1.0
    t = 0.01
    alpha = 0.05

    # Hoeffding two-sided 必要本数
    nH2 = (R^2 / (2 * t^2)) * log(2 / alpha)
    # Bernstein two-sided 相当: 2*exp(...)<=alpha -> exp(...)<=alpha/2
    nB2 = ((2 * varX) / t^2 + (2 * M) / (3 * t)) * log(2 / alpha)

    @test isapprox(nH2, 18444.397; atol=1.0) # ~1.84e4
    @test nB2 < nH2
    # Var=0.0099 << R^2/4=0.25 なので改善が非常に大きい
    ratio = nB2 / nH2
    @test ratio < 0.10
    @test isapprox(nB2, 976.0; atol=10.0)

    # bound の直接比較（同じ n で Bernstein の方が小さい = タイト）
    n = 2000
    h = hoeffding_two_sided(n, R, t)
    b = bernstein_two_sided(n, varX, M, t)
    @test b < h
    @test b < 0.1
    @test h > 0.8

    # 2) さらに小さい p=0.001: Var=0.000999 で改善がさらに大きい。
    p2 = 0.001
    var2 = p2 * (1 - p2)
    nB2_rare = ((2 * var2) / t^2 + (2 * M) / (3 * t)) * log(2 / alpha)
    @test nB2_rare < nB2
    @test nB2_rare / nH2 < 0.03

    # 3) 最大分散 p=0.5: Var=0.25 = R^2/4 で Bernstein の分散項は Hoeffding と同等。
    #    さらに線形項 2*M/(3*t)（M=0.5）が加わるので Bernstein はわずかに弱い/同等になることもある。
    var05 = 0.25
    M05 = 0.5
    nB2_05 = ((2 * var05) / t^2 + (2 * M05) / (3 * t)) * log(2 / alpha)
    @test nB2_05 / nH2 > 0.95
    @test nB2_05 / nH2 < 1.10   # ほぼ同等（線形項ぶんだけ僅差）

    # 4) t が小さいと分散項 2*Var/t^2 が支配し改善が大きい。t が大きいと線形項が相対的に効く。
    t_small = 0.001
    t_large = 0.2
    nB_small = ((2 * varX) / t_small^2 + (2 * M) / (3 * t_small)) * log(2 / alpha)
    nH_small = hoeffding_n(R, t_small, alpha)
    nB_large = ((2 * varX) / t_large^2 + (2 * M) / (3 * t_large)) * log(2 / alpha)
    nH_large = hoeffding_n(R, t_large, alpha)
    @test nB_small / nH_small < 0.05   # 小 t: 分散項が支配
    @test nB_large / nH_large < 0.60   # 大 t: 線形項寄与もあり改善は縮む

    # 5) 単調性: 分散が小さいほど Bernstein はタイト。
    @test bernstein_one_sided(1000, 0.001, 1.0, 0.05) < bernstein_one_sided(1000, 0.01, 1.0, 0.05)
    @test bernstein_one_sided(1000, 0.01, 1.0, 0.05) < bernstein_one_sided(1000, 0.25, 1.0, 0.05)

    @printf("Bernstein vs Hoeffding (t=%.3f alpha=%.2f R=1): p=0.01 nH2=%.0f nB2=%.0f ratio=%.3f; p=0.001 nB2=%.0f ratio=%.3f; p=0.5 ratio=%.3f; bound@n=2000 H=%.3f B=%.4f\n",
            t, alpha, nH2, nB2, ratio, nB2_rare, nB2_rare / nH2, nB2_05 / nH2, h, b)
end
