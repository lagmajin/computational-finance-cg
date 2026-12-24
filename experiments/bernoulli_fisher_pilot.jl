# julia --startup-file=no experiments/bernoulli_fisher_pilot.jl
# パイロット MLE の Fisher 情報/Cramér-Rao 下限と相対誤差。
# ベルヌーイ X~Bernoulli(p), k 成功, p_hat=k/n。信用デフォルト確率推定と同じ構造で、
# 深い MLMC レベルの低い脱出確率・ゼロヒット問題 (mlmc_pilot_zeros, R4) の正則領域の基準。
using Test, Printf

mle_var(p, n) = p*(1-p)/n                 # = 1 / I_n, I_n = n/[p(1-p)]
fisher_info(p) = 1/(p*(1-p))             # 標本 1 個あたり
relative_se_sq(p, n) = (1-p)/(n*p)       # Var(p_hat)/p^2

@testset "Bernoulli Fisher information and pilot relative error" begin
    # 厳密有理数 p=3/10, n=50。
    p, n = 3//10, 50
    @test mle_var(p, n) == 21//5000            # 0.0042
    @test fisher_info(p) == 100//21
    @test 1/(n*fisher_info(p)) == mle_var(p, n)   # Cramér-Rao 等号 (MLE は達成)
    @test relative_se_sq(p, n) == 7//150

    # p=1/2 で Fisher 情報は最小 (分散最大)、p->0,1 で情報は発散。
    @test fisher_info(1//2) == 4
    @test fisher_info(1//10) > fisher_info(1//2)

    # 希少レベル p=5.4e-5, パイロット 2000: np=0.108, ゼロヒット ~e^-np=0.898。
    pf, nf = 5.4e-5, 2000
    @test isapprox(pf*nf, 0.108; atol=1e-9)
    @test isapprox(exp(-pf*nf), 0.8976; atol=5e-4)
    # 相対 SE 10% に必要な n ~ (1-p)/(p rel^2) ≈ 1.85e6 (パイロット 2000 の ~900 倍)。
    n_req = (1-pf)/(pf*0.1^2)
    @test isapprox(n_req, 1.85e6; rtol=2e-2)
    # np << 1 では漸近正規/Fisher 自体が信頼できず、正確な CP 上限・ゼロ時方策が要る
    # (R4 tail floor, mlmc_zero_policy_sweep, 高 albedo 外れ値 0.725)。

    @printf("p=3/10 n=50: Var(p_hat)=%s; rare p=%.1e pilot=%d np=%.3f P0=%.3f n(rel=.1)~%.2e\n",
            string(mle_var(p, n)), pf, nf, pf*nf, exp(-pf*nf), n_req)
end
