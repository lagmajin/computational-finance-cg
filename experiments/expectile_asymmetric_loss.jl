# julia --startup-file=no experiments/expectile_asymmetric_loss.jl
# Expectile (非対称二乗損失最小化) の exact core。
# VaR/ES/CVaR のリスク尺度スレッド (cvar_coherent_subadditivity.jl, expected_shortfall_var.jl)
# に対し、expectile は「elicitable かつ (tau>=1/2 で) coherent」な近代的リスク尺度。
# 金融の expectile regression・バックテスト/FRTB 議論と同じ構造で、CG の firefly/外れ値
# 適応閾値 (tail_risk_floor, MoM, DRO) に対し「分位点ではなく大きさに反応する」代替尺度を与える。
# 2 点分布 x1<x<x2 では FOC から expectile が加重平均として厳密に解ける。
using Test, Printf

# X in {x1,x2}, P(x1)=p1, P(x2)=p2=1-p1。tau-expectile e in (x1,x2) は
#   (1-tau) p1 (e-x1) = tau p2 (x2-e)   (非対称二乗損失の微分=0)
# => e = (A x1 + B x2)/(A+B), A=(1-tau)p1, B=tau p2。
function expectile_2point(x1, x2, p1, tau)
    p2 = 1 - p1
    A = (1 - tau) * p1
    B = tau * p2
    e = (A*x1 + B*x2) / (A + B)
    return e, A, B, p2
end

# 非対称二乗損失 L(e)=tau E[(X-e)_+^2]+(1-tau) E[(e-X)_+^2] の FOC 残差。
foc_residual(x1, x2, p1, p2, tau, e) =
    (1-tau)*p1*(e-x1) - tau*p2*(x2-e)

@testset "Expectile: asymmetric squared-loss minimizer (2-point exact)" begin
    x1, x2 = 0, 4
    p1 = 1//2

    # tau=1/2 は通常の平均 (対称二乗損失)。
    e_half, A_h, B_h, p2 = expectile_2point(x1, x2, p1, 1//2)
    @test p2 == 1//2
    @test e_half == 2
    @test A_h == B_h == 1//4
    @test foc_residual(x1, x2, p1, p2, 1//2, e_half) == 0

    # tau=3/4 (保守的/上側リスク重み): e=3。
    e_hi, A_hi, B_hi, _ = expectile_2point(x1, x2, p1, 3//4)
    @test A_hi == 1//8
    @test B_hi == 3//8
    @test e_hi == 3
    @test x1 < e_hi < x2
    @test foc_residual(x1, x2, p1, p2, 3//4, e_hi) == 0
    # 凸性: 二階微分 2(A+B)>0 で停留点は唯一の最小点。
    @test 2*(A_hi + B_hi) > 0

    # tau=1/4 (楽観的/下側): e=1。
    e_lo, A_lo, B_lo, _ = expectile_2point(x1, x2, p1, 1//4)
    @test A_lo == 3//8
    @test B_lo == 1//8
    @test e_lo == 1
    @test foc_residual(x1, x2, p1, p2, 1//4, e_lo) == 0

    # tau 単調性: 1/4 -> 1/2 -> 3/4 で 1,2,3。
    @test e_lo < e_half < e_hi

    # 任意 tau グリッドで FOC 成立・e は [x1,x2] 内の凸結合。
    for tau in (1//4, 1//3, 1//2, 2//3, 3//4)
        e, A, B, pp2 = expectile_2point(x1, x2, p1, tau)
        @test foc_residual(x1, x2, p1, pp2, tau, e) == 0
        @test x1 <= e <= x2
        @test A > 0 && B > 0
    end

    # firefly 的な稀な大損失: 75% が 0, 25% が 4 (mean=1)。
    # tau=3/4 の expectile は e=2 で mean より上・x2 より下。分位点 VaR(0.75)=0 が
    # 損失を無視するのと対照的に、expectile は損失の「大きさ」に反応する。
    pf1 = 3//4
    ef, Af, Bf, pf2 = expectile_2point(0, 4, pf1, 3//4)
    @test pf2 == 1//4
    @test Af == 3//16
    @test Bf == 3//16
    @test ef == 2
    mean_f = pf1*0 + pf2*4
    @test mean_f == 1
    @test mean_f < ef < 4
    @test foc_residual(0, 4, pf1, pf2, 3//4, ef) == 0
    # この toy の worst 25% 条件付き平均 (ES 0.75 相当) は 4。VaR=0, expectile=2, ES=4。
    @test (pf2 * 4) / pf2 == 4

    @printf("Expectile 0/4 p=1/2: tau=1/4 e=%s, 1/2 e=%s(mean), 3/4 e=%s; firefly 75%%@0/25%%@4 mean=1 VaR=.75=0 expectile=%s ES=4\n",
            string(e_lo), string(e_half), string(e_hi), string(ef))
end
