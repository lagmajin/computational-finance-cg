# julia --startup-file=no experiments/epidemic_sir_r0.jl
# 感染症 SIR 平均場モデルと基本再生産数 R0・集団免疫閾値の exact core。
# 感受性 S / 感染 I / 回復 R (N=S+I+R):  dS/dt=-β S I/N, dI/dt=β S I/N-γ I, dR/dt=γ I。
# 1 感染者が感受性母集団にばらまく二次感染の期待数 R0=β/γ (指数感染期間・Poisson 接触の平均)。
# 免疫割合 p で実効再生産数 R_eff=R0(1-p);  R_eff<=1 で感染は減衰。集団免疫閾値 HIT=1-1/R0。
# memoryless_survival_hazard (指数感染期間), poisson_thinning_superposition (接触/分割),
# tail_floor / gamma_poisson_rate (稀事象・件数推論) と確率過程・ハザード系で接続するが、
# ここは区画疫学の決定論的平均場と再生産数・閾値の新しい OR/応用数学モデル。
using Test, Printf

r0(beta, gamma) = beta / gamma
herd_immunity_threshold(R0) = 1 - 1/R0
effective_R(R0, immune_frac) = R0 * (1 - immune_frac)

@testset "SIR mean-field: R0, herd immunity threshold, effective reproduction" begin
    # β=2/5, γ=1/5 -> R0=2。
    beta, gamma = 2//5, 1//5
    R = r0(beta, gamma)
    @test R == 2

    # 集団免疫閾値 HIT=1-1/R0=1/2。
    hit = herd_immunity_threshold(R)
    @test hit == 1//2

    # 免疫割合 p: p=0 で R_eff=R0, p=HIT でちょうど 1, p>HIT で 1 未満。
    @test effective_R(R, 0) == R
    @test effective_R(R, hit) == 1
    @test effective_R(R, 3//4) < 1
    @test effective_R(R, 3//4) == 1//2

    # R0 が大きいほど HIT は高い: 2->1/2, 3->2/3, 4->3/4。
    @test herd_immunity_threshold(2//1) == 1//2
    @test herd_immunity_threshold(3//1) == 2//3
    @test herd_immunity_threshold(4//1) == 3//4
    @test herd_immunity_threshold(4//1) > herd_immunity_threshold(2//1)

    # β (感染率) 増で R0 増、γ (回復率) 増で R0 減。
    @test r0(3//5, gamma) > R
    @test r0(beta, 2//5) < R

    # 指数/ポアソン過程との対応: 平均感染期間 1/γ、接触率 β の定常ハザードなら R0=β/γ。
    @test (1/gamma) * beta == R

    @printf("SIR: beta=%s gamma=%s R0=%s; HIT=1-1/R0=%s; R_eff at p=3/4 = %s (<1); higher R0 needs higher immune coverage\n",
            string(beta), string(gamma), string(R), string(hit),
            string(effective_R(R, 3//4)))
end
