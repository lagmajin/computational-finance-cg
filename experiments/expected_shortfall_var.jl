# julia --startup-file=no experiments/expected_shortfall_var.jl
# 金融規制の尾部リスク尺度: VaR と期待ショートフォール (ES/CVaR) を離散分布で exact 計算。
# VaR は分位点以下の損失しか見ず、VaR を超える稀な大損失の大きさを無視する。
# ES = (1/(1-alpha)) E[L 1{L > VaR}] は worst (1-alpha) 尾部の平均損失。
using Test, Printf

# losses/probs は昇順。VaR = CDF が初めて alpha 以上になる最小損失。
function var_es(losses, probs, alpha)
    cdf = 0//1
    VaR = first(losses)
    for (l, p) in zip(losses, probs)
        cdf += p
        if cdf >= alpha
            VaR = l
            break
        end
    end
    tail_mass = 1 - alpha
    tail_expect = sum(p*l for (l, p) in zip(losses, probs) if l > VaR; init=0//1)
    ES = tail_expect / tail_mass
    return VaR, ES, tail_expect
end

@testset "Exact discrete VaR and expected shortfall" begin
    # 損失 0,1,4 / 確率 1/2,1/4,1/4。alpha=3/4。
    losses = (0, 1, 4)
    probs = (1//2, 1//4, 1//4)
    alpha = 3//4

    VaR, ES, tail_expect = var_es(losses, probs, alpha)
    # CDF: 0 -> 1/2 < 3/4, 1 -> 3/4 >= 3/4 で VaR=1。
    @test VaR == 1
    # VaR 超過は損失 4 (確率 1/4) のみ。尾部期待値 = (1/4)*4 = 1。
    @test tail_expect == 1
    @test 1 - alpha == 1//4
    # ES = 1 / (1/4) = 4。VaR=1 が見落とす大損失 4 を ES は平均する。
    @test ES == 4
    @test ES >= VaR

    @printf("alpha=%s: VaR=%s, ES=%s (tail mean beyond VaR); ES>=VaR\n",
            string(alpha), string(VaR), string(ES))
end
