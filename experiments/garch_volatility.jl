# julia --startup-file=no experiments/garch_volatility.jl
# GARCH(1,1) ボラティリティ再帰と長期分散の exact core。
#   sigma2_{t+1} = omega + alpha r_t^2 + beta sigma2_t,  alpha+beta<1 (定常)。
# 長期(無条件)分散 sigma_bar^2 = omega/(1-alpha-beta), 持続性 persistence=alpha+beta。
# EWMA/RiskMetrics (kalman_ewma_identity.jl) は omega=0, alpha+beta=1 で平均回復しない
# 特殊ケース。GARCH は omega>0 と alpha+beta<1 で平均回復するボラティリティ・クラスタリングを
# 表す。OU 平均回帰 (ou_mean_reversion.jl) の分散版。
using Test, Printf

garch_next(omega, alpha, beta, r2, sigma2_prev) =
    omega + alpha*r2 + beta*sigma2_prev
garch_persistence(alpha, beta) = alpha + beta
garch_long_run(omega, alpha, beta) = omega / (1 - alpha - beta)

@testset "GARCH(1,1): recursion, persistence, mean-reverting variance" begin
    omega, alpha, beta = 1//1, 1//10, 4//5

    # 持続性 9/10 < 1 で定常、長期分散 = 1/(1/10)=10。
    pers = garch_persistence(alpha, beta)
    @test pers == 9//10
    @test pers < 1
    denom = 1 - pers
    @test denom == 1//10
    @test garch_long_run(omega, alpha, beta) == 10

    # 長期分散が固定点: r2=sigma2=10, 前回 sigma2=10 なら次も 10。
    sigma_lr = garch_long_run(omega, alpha, beta)
    @test garch_next(omega, alpha, beta, sigma_lr, sigma_lr) == sigma_lr

    # 1 ステップ: r2=1, 前回 sigma2=4 -> 1 + 1/10 + (4/5)*4 = 43/10。
    @test garch_next(omega, alpha, beta, 1, 4) == 43//10

    # 平均回復: 高ボラ sigma2=20 は長期 10 へ向かい、低ボラ 4 は長期へ向かう (r2 が平均的なら)。
    # E[r2]=sigma_bar^2=10 のとき E[next]=omega+(alpha+beta)sigma = 1+(9/10)sigma。
    expected_next(sigma) = omega + pers*sigma
    @test expected_next(20) < 20    # 20 -> 19 (長期 10 側へ低下)
    @test expected_next(4) > 4      # 4 -> 4.6 (長期 10 側へ上昇)
    @test expected_next(10) == 10   # 固定

    # EWMA 特殊ケース: omega=0, alpha+beta=1 は長期分散への平均回復なし (denom 0)。
    ewma_a, ewma_b = 1//10, 9//10
    @test ewma_a + ewma_b == 1
    @test garch_next(0, ewma_a, ewma_b, 1, 4) == ewma_a*1 + ewma_b*4

    @printf("GARCH(1,1): omega=%s alpha=%s beta=%s persistence=%s long-run var=%s; one-step r2=1,sig=4 -> %s; mean-reverts to 10\n",
            string(omega), string(alpha), string(beta), string(pers),
            string(sigma_lr), string(garch_next(omega, alpha, beta, 1, 4)))
end
