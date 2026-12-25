# julia --startup-file=no experiments/beta_binomial_credible.jl
# Beta-Binomial 共役事前分布による希少ヒット確率の事後推定と信用区間の exact core。
# 信用デフォルト確率・保険事故確率の推定 (ゼロデフォルト/低事故ポートフォリオ) と同じ構造で、
# 深い MLMC レベルのゼロヒット問題 (bernoulli_fisher_pilot.jl, tail_risk_floor.jl,
# mlmc_zero_policy_sweep, 高 albedo 外れ値 0.725) のベイズ側の正則化と不確かさの定量化に対応する。
# Bühlmann credibility (credibility_shrinkage.jl) の経験的ベイズ/線形縮小の本格ベイズ版で、
# 共役 Beta-Binomial では事後平均が z = n/(n+a+b) の credibility 形に正確になる。
using Test, Printf

# 事前 p ~ Beta(a,b) (a,b は正の整数)、データ K ~ Binomial(n,p), k ヒット。
# 共役性: 事後 p|k ~ Beta(a+k, b+n-k)。S = a+b+n。
post_alpha(a, k) = a + k
post_beta(b, n, k) = b + n - k
post_total(a, b, n) = a + b + n
post_mean(a, b, n, k) = (a + k) // (a + b + n)
post_var(a, b, n, k) = (a + k) * (b + n - k) // ((a + b + n)^2 * (a + b + n + 1))
prior_mean(a, b) = a // (a + b)
prior_strength(a, b) = a + b

# Beta(1, β) の CDF: I_u(1,β) = 1 - (1-u)^β (整数 β では u の多項式 → Rational 検算可)。
cdf_beta1(beta_param, u) = 1 - (1 - u)^beta_param

@testset "Beta-Binomial conjugate posterior and rare zero-hit credibility" begin
    # 1) 一様事前 Beta(1,1), n=10, k=3: 事後 Beta(4,8)。
    a, b, n, k = 1, 1, 10, 3
    α, β, S = post_alpha(a, k), post_beta(b, n, k), post_total(a, b, n)
    @test α == 4
    @test β == 8
    @test S == 12
    @test post_mean(a, b, n, k) == 1//3
    @test post_var(a, b, n, k) == 2//117

    # 事後平均 = credibility 縮小 z(k/n) + (1-z) μ0, z=n/(n+k0), k0=a+b, μ0=a/(a+b)。
    μ0, k0 = prior_mean(a, b), prior_strength(a, b)
    @test μ0 == 1//2
    @test k0 == 2
    z = n // (n + k0)
    @test z == 5//6
    @test z * (k // n) + (1 - z) * μ0 == post_mean(a, b, n, k)

    # 別の整数事前 Beta(2,2), n=8, k=1: 事後 Beta(3,9), 平均 1/4, 分散 3/208。
    a2, b2, n2, k2 = 2, 2, 8, 1
    @test post_alpha(a2, k2) == 3
    @test post_beta(b2, n2, k2) == 9
    @test post_total(a2, b2, n2) == 12
    @test post_mean(a2, b2, n2, k2) == 1//4
    @test post_var(a2, b2, n2, k2) == 3//208
    μ0_2, k0_2 = prior_mean(a2, b2), prior_strength(a2, b2)
    z2 = n2 // (n2 + k0_2)
    @test μ0_2 == 1//2
    @test k0_2 == 4
    @test z2 == 2//3
    @test z2 * (k2 // n2) + (1 - z2) * μ0_2 == post_mean(a2, b2, n2, k2)

    # 2) ゼロヒット・一様事前: k=0 でも事後は Beta(1,n+1) に正則化され、MLE=0 に崩れない。
    nz = 3
    αz, βz, Sz = post_alpha(1, 0), post_beta(1, nz, 0), post_total(1, 1, nz)
    @test αz == 1
    @test βz == nz + 1
    @test Sz == nz + 2
    @test post_mean(1, 1, nz, 0) == 1//(nz + 2)
    @test post_var(1, 1, nz, 0) == (nz + 1) // ((nz + 2)^2 * (nz + 3))
    @test post_mean(1, 1, nz, 0) > 0     # 標本分散 0 の MLE と違い事後平均は正
    @test post_var(1, 1, nz, 0) > 0     # 事後分散も正 (不確かさが消えない)
    # CDF は端点と有理点で厳密。
    @test cdf_beta1(nz + 1, 0//1) == 0
    @test cdf_beta1(nz + 1, 1//1) == 1
    @test cdf_beta1(nz + 1, 1//2) == 15//16
    @test cdf_beta1(nz + 1, 1//4) == 175//256   # 1-(3/4)^4

    # 3) 頻度論 CP ゼロヒット上限 vs 一様ベイズ事後: 厳密有理数の関係式。
    # CP は (1-p_U)^n = α_cp で p_U を決める。有理 q=1-p_U と n を選び α_cp=q^n とする。
    n3, q = 3, 1//2
    pU = 1 - q
    αcp = q^n3
    @test pU == 1//2
    @test αcp == 1//8
    @test (1 - pU)^n3 == αcp                       # CP 較正 (1-p_U)^n = α
    bayes_at_pU = cdf_beta1(n3 + 1, pU)            # Beta(1,n+1) 事後の p_U 以下の確率
    @test bayes_at_pU == 15//16                    # 1-(1/2)^4
    # = (1-α_cp) + α_cp p_U = 1-α_cp q  (> 名目 1-α_cp): CP 上限は一様事前の事後から見て保守的。
    @test bayes_at_pU == (1 - αcp) + αcp * pU
    @test bayes_at_pU > (1 - αcp)

    # 4) 実規模の希少ヒット (Float64, 厳密 Rational ではなく参考値)。
    #    n=2000 ゼロヒット: CP p_U=1-0.05^(1/n) ≈ 0.001497 (notes mlmc_zero_policy_sweep)、
    #    一様ベイズ信用上限 u_B=1-0.05^(1/(n+1)) は CP より僅かに小さく、事後平均 1/(n+2) はさらに小さい。
    nf, αf = 2000, 0.05
    pCP = 1 - αf^(1/nf)
    uB = 1 - αf^(1/(nf + 1))
    mB = 1 / (nf + 2)
    @test isapprox(pCP, 0.001497; rtol=2e-3)
    @test uB < pCP
    @test mB < pCP
    # 既存 Fisher pilot と同じ希少レベル p=5.4e-5, n=2000 のゼロヒット率 ~e^-np。
    @test isapprox(exp(-5.4e-5 * nf), 0.8976; atol=5e-4)

    @printf("Beta-Binomial: uniform zero-hit n=3 -> Beta(1,4) mean=%s var=%s CDF(1/2)=%s; n=2000 zero-hit CP=%.3e BayesUpper=%.3e postMean=%.3e (Bayes upper < CP); P0(p=5.4e-5)=%.3f\n", string(1//5), string(2//75), string(15//16), pCP, uB, mB, exp(-5.4e-5 * nf))
end
