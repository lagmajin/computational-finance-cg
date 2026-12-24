# julia --startup-file=no experiments/ou_mean_reversion.jl
# 連続時間平均回帰過程 Ornstein-Uhlenbeck / Vasicek:
# dX = kappa(theta-X) dt + sigma dW の exact AR(1) 離散化・定常分散・半減期。
# EWMA/ゲイン追跡・Kalman (kalman_ewma_identity.jl)・レジーム滞留
# (regime_switching_markov.jl) の連続 SDE 版で、金融の金利/ボラティリティ・モデル。
using Test, Printf

ou_phi(kappa, dt) = exp(-kappa*dt)
ou_cond_var(sig2, kappa, dt) = sig2*(1 - exp(-2*kappa*dt))/(2*kappa)
ou_stationary_var(sig2, kappa) = sig2/(2*kappa)
ou_halflife(kappa) = log(2)/kappa
# EWMA 履歴重み beta を連続減衰に対応させる kappa = -log(beta)/dt。
ewma_to_kappa(beta, dt) = -log(beta)/dt

@testset "OU exact discretization and persistence timescales" begin
    kappa, sig2, dt = 0.5, 1.0, 1.0
    phi = ou_phi(kappa, dt)
    @test isapprox(phi, 0.6065; atol=5e-4)                 # e^-0.5
    q = ou_cond_var(sig2, kappa, dt)
    @test isapprox(q, 1 - phi^2; atol=1e-12)               # 2kappa=1
    @test isapprox(q, 0.6321; atol=5e-4)
    @test isapprox(ou_stationary_var(sig2, kappa), 1.0; atol=1e-12)
    @test isapprox(ou_halflife(kappa), 1.386; atol=5e-3)  # ln2/0.5

    # 強い平均回帰 (kappa 大) ほど phi は 0 に近く、半減期は短い。
    @test ou_phi(2.0, dt) < phi < ou_phi(0.1, dt)
    @test ou_halflife(2.0) < ou_halflife(0.1)

    # EWMA beta=0.9 の連続対応 kappa ~0.1054, OU 半減期 ~6.58 step。
    beta = 0.9
    k = ewma_to_kappa(beta, dt)
    @test isapprox(k, 0.1054; atol=5e-4)
    @test isapprox(ou_halflife(k), 6.58; atol=5e-2)
    # 注: EWMA メモリ 1/(1-beta)=10 と OU 半減期 ln2/k は別規約で、
    # 両者は持続性の長さを示すが一致はしない (離散幾何滞留 1/p=10 とも別)。

    @printf("OU kappa=%.2f: phi=%.4f q=%.4f statVar=%.3f half=%.3f; EWMA 0.9 -> kappa=%.4f half=%.2f\n",
            kappa, phi, q, ou_stationary_var(sig2,kappa), ou_halflife(kappa), k, ou_halflife(k))
end
