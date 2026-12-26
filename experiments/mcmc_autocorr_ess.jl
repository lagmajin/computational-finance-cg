# julia --startup-file=no experiments/mcmc_autocorr_ess.jl
# MCMC 自己相関による有効サンプルサイズ (ESS) / 積分自己相関時間の exact core。
# MH/MCMC (metropolis_hastings_detailed_balance.jl) の連鎖は独立でなく、lag-k 自己相関 ρ_k が
# 平均の分散を膨らませる。AR(1) 的 ρ_k=ρ^k (|ρ|<1) で:
#   τ_int = 1/2 + Σ_{k>=1} ρ^k = (1+ρ)/(2(1-ρ)),   ESS = n/(2 τ_int) = n (1-ρ)/(1+ρ)。
# Kish ESS (kish_ess_weight_degeneracy.jl: IS 重みの (Σw)^2/Σw^2) や design effect
# (correlated_design_effect.jl: クラスタ/対相関 N/(1+(N-1)ρ)) とは別の、時系列・連鎖の ESS。
# 負の相関 (antithetic/CRN) は ESS を n 超に増やす (antithetic_variates_pairing, crn_paired_difference)。
using Test, Printf

tau_int_ar1(rho) = (1 + rho) / (2*(1 - rho))
ess_ar1(n, rho) = n * (1 - rho) / (1 + rho)

@testset "MCMC autocorrelation ESS: integrated time and serial dependence" begin
    n = 30

    # 独立 ρ=0: τ=1/2, ESS=n。
    @test tau_int_ar1(0) == 1//2
    @test ess_ar1(n, 0) == n

    # 正の自己相関 ρ=1/2: τ=3/2, ESS=n/3 (30 -> 10)。
    rho = 1//2
    @test tau_int_ar1(rho) == 3//2
    @test ess_ar1(n, rho) == n//3
    @test ess_ar1(30, rho) == 10

    # 負の相関 ρ=-1/2 (対偶/CRN 的): τ=1/6, ESS=3n (アンチコリレーションで精度向上)。
    rho_neg = -1//2
    @test tau_int_ar1(rho_neg) == 1//6
    @test ess_ar1(n, rho_neg) == 3*n
    @test ess_ar1(n, rho_neg) > n

    # ρ→1 で ESS→0 (強い正の自己相関は連鎖を冗長に)。単調減少。
    @test ess_ar1(n, 1//2) < ess_ar1(n, 0)
    @test ess_ar1(n, 0) < ess_ar1(n, -1//2)
    @test ess_ar1(n, 3//4) < ess_ar1(n, 1//2)

    # 積分自己相関時間の定義 1/2 + ρ/(1-ρ) が閉形式 (1+ρ)/(2(1-ρ)) と一致。
    for r in (0, 1//4, 1//2, -1//4)
        direct = 1//2 + r/(1-r)
        @test direct == tau_int_ar1(r)
    end

    # 区別: これは MCMC 時系列の ESS。IS 重みの Kish ESS やクラスタ design effect とは別概念
    # (note 参照) だが、いずれも「独立等価な情報量」を相関・重みから割り引く。

    @printf("MCMC ESS: rho=0 tau=%s ESS=%s; rho=+1/2 tau=%s ESS=%s (n=%s ->%s); rho=-1/2 tau=%s ESS=%s (>n antithetic); serial corr discounts chain samples\n",
            string(tau_int_ar1(0)), string(ess_ar1(n,0)),
            string(tau_int_ar1(rho)), string(ess_ar1(n,rho)), string(n), string(ess_ar1(30,rho)),
            string(tau_int_ar1(rho_neg)), string(ess_ar1(n,rho_neg)))
end
