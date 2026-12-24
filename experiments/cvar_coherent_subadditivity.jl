# julia --startup-file=no experiments/cvar_coherent_subadditivity.jl
# CVaR/ES のコヒーレンス (VaR は劣加法性を破る) と Rockafellar-Uryasev 表現。
# expected_shortfall_var.jl の離散 ES を、Acerbi-Tasche の一般形 (cdf が alpha を飛ぶ離散分布)
# と RU 最小化 t + E[(L-t)+]/(1-alpha) で補強する。金融規制 (FRTB) の VaR→ES 移行の核心。
using Test, Printf

# VaR = inf{l : P(L<=l) >= alpha} (昇順 losses/probs)
function value_at_risk(losses, probs, alpha)
    cdf = 0//1
    for (l, p) in zip(losses, probs)
        cdf += p
        if cdf >= alpha
            return l, cdf
        end
    end
    return last(losses), cdf
end

# Acerbi-Tasche / Rockafellar-Uryasev と一致する離散 CVaR(ES)。
# cdf が alpha をちょうど跨ぐときは従来の tail-excess/(1-alpha) と同値。
function cvar_es(losses, probs, alpha)
    VaR, cdf_at_var = value_at_risk(losses, probs, alpha)
    tail_excess = sum(p*l for (l, p) in zip(losses, probs) if l > VaR; init=0//1)
    ES = (tail_excess + VaR * (cdf_at_var - alpha)) // (1 - alpha)
    return VaR, ES, cdf_at_var
end

# Rockafellar-Uryasev 目的関数 phi(t) = t + E[(L-t)+]/(1-alpha)
function ru_phi(losses, probs, alpha, t)
    eplus = sum(p * max(l - t, 0//1) for (l, p) in zip(losses, probs))
    return t + eplus // (1 - alpha)
end

@testset "CVaR coherence/subadditivity and Rockafellar-Uryasev representation" begin
    # 1) 既存 example (expected_shortfall_var.jl): cdf が alpha をちょうど跨ぐ特殊ケース。
    L1 = (0, 1, 4); P1 = (1//2, 1//4, 1//4); a1 = 3//4
    VaR1, ES1, cdf1 = cvar_es(L1, P1, a1)
    @test VaR1 == 1
    @test cdf1 == 3//4                         # ちょうど alpha -> 調整項 0
    @test ES1 == 4
    # RU: min_t phi(t) = ES, minimizer は VaR を含む。
    @test ru_phi(L1, P1, a1, -1) == 8
    @test ru_phi(L1, P1, a1, 0) == 5
    @test ru_phi(L1, P1, a1, 1//2) == 9//2
    @test ru_phi(L1, P1, a1, 1) == 4            # VaR で最小
    @test ru_phi(L1, P1, a1, 2) == 4            # 離散で平坦区間
    @test ru_phi(L1, P1, a1, 4) == 4
    @test ru_phi(L1, P1, a1, 5) == 5
    @test ru_phi(L1, P1, a1, 1) == ES1
    @test all(ru_phi(L1, P1, a1, t) >= ES1 for t in (-1, 0, 1//2, 1, 2, 4, 5))

    # 2) VaR の劣加法性失敗 / ES の劣加法性 (canonical 2-bond default portfolio)。
    # 各 bond: loss 100 w.p. 1/25, else 0. alpha=19/20.
    LA = (0, 100); PA = (24//25, 1//25); alpha = 19//20
    VaRA, ESA, cdfA = cvar_es(LA, PA, alpha)
    @test VaRA == 0
    @test cdfA == 24//25                        # 0.96 > 0.95 (alpha を飛ぶ)
    @test ESA == 80                             # 20 * (1/25*100) = 80

    # 独立ポートフォリオ A+B。
    LAB = (0, 100, 200)
    PAB = (576//625, 48//625, 1//625)           # (24/25)^2, 2*24/625, (1/25)^2
    @test sum(PAB) == 1
    VaRAB, ESAB, cdfAB = cvar_es(LAB, PAB, alpha)
    @test cdfAB == 624//625                     # cdf(0)=576/625 < alpha, cdf(100)=624/625 >= alpha
    @test VaRAB == 100
    # ES = (E[L 1{L>100}] + VaR*(P(L<=100)-alpha)) / (1-alpha)
    #    = ((1/625)*200 + 100*(624/625 - 19/20)) / (1/20)
    #    = (8/25 + 121/25) / (1/20) = (129/25) * 20 = 516/5 = 103.2
    @test ESAB == 516//5

    # VaR は非劣加法: VaR(A+B)=100 > VaR(A)+VaR(B)=0。
    @test VaRAB > VaRA + VaRA
    # ES(CVaR) は劣加法 (coherent): 103.2 <= 80+80。
    @test ESAB <= ESA + ESA

    # RU on the bond / portfolio (minimizer at VaR, value = ES).
    @test ru_phi(LA, PA, alpha, 0) == ESA
    @test ru_phi(LA, PA, alpha, 50) == 90
    @test ru_phi(LA, PA, alpha, -10) == 270
    @test all(ru_phi(LA, PA, alpha, t) >= ESA for t in (-10, 0, 50, 100))

    @test ru_phi(LAB, PAB, alpha, 100) == ESAB
    @test ru_phi(LAB, PAB, alpha, 0) == 160
    @test all(ru_phi(LAB, PAB, alpha, t) >= ESAB for t in (0, 50, 100, 150, 200))

    @printf("VaR non-subadditive: VaR(A+B)=%s > %s+%s; ES coherent: ES(A+B)=%s <= %s (RU min at VaR=%s)\n",
            string(VaRAB), string(VaRA), string(VaRA), string(ESAB), string(ESA+ESA), string(VaR1))
end
