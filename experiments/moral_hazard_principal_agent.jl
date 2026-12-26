# julia --startup-file=no experiments/moral_hazard_principal_agent.jl
# プリンシパル＝エージェント (雇用者-労働者) のモラルハザード exact core。
# 隠された行動 (hidden action): エージェントが高努力 H (成功確率 pH, 努力費用 c) または
# 低努力 L (成功確率 pL<pH, 費用 0) を選ぶ。成功で V, 失敗で 0 をプリンシパルが得る。
# 契約は成功時ボーナス b・失敗時 0 (base 0)。限定責任: 罰金は課せず賃金は常に非負。
#   エージェント期待効用  H: pH*b - c,  L: pL*b。
#   IC (H を誘引): pH*b - c >= pL*b  =>  b >= c/(pH-pL)。最小ボーナス b*=c/(pH-pL)。
# 限定責任レント: b* でもエージェントは EU_H = pH*b*-c = c*pL/(pH-pL) > 0 の情報レントを得る
# (努力を観測できる first-best なら賃金 c で済み、レントは移転)。レントが高いとプリンシパルは
# H 誘引を諦め低努力へ。adverse_selection_lemons (契約前の隠れた型) と対になる契約理論で、
# nash_prisoners_dilemma / mixed_strategy_nash (戦略的インセンティブ)、newsvendor (臨界比)、
# evpi_evsi (努力観測=モニタリングの価値=レント/DWL) と接続する。
using Test, Printf

ic_bonus(pH, pL, c) = c/(pH - pL)
eu_high(pH, b, c) = pH*b - c
eu_low(pL, b) = pL*b
information_rent(pH, pL, c) = c*pL/(pH - pL)   # b* での EU_H = 期待ボーナス - 努力費用
profit_high_effort(pH, V, b) = pH*(V - b)      # 成功時のみ b 支払い
first_best_profit(pH, V, c) = pH*V - c         # 努力観測可能: H に費用 c を補償
profit_low_effort(pL, V) = pL*V                # b=0 で L を受け入れる

@testset "Principal-agent moral hazard: IC bonus, LL rent, and under-incentive inefficiency" begin
    pH, pL, c, V = 1//2, 1//4, 1, 10

    # 最小 IC ボーナス b*=c/(pH-pL)=4。
    bstar = ic_bonus(pH, pL, c)
    @test bstar == 4

    # b* で IC は結合 (H と L の期待効用が等しい)。限定責任 (賃金非負) と参加 (EU>=0) も満たす。
    @test eu_high(pH, bstar, c) == eu_low(pL, bstar)
    @test eu_high(pH, bstar, c) == 1
    @test bstar >= 0
    @test eu_high(pH, bstar, c) >= 0

    # b<b* なら IC 失敗で L、b>b* なら H を厳密に選好。
    @test eu_high(pH, 3, c) < eu_low(pL, 3)
    @test eu_high(pH, 5, c) > eu_low(pL, 5)

    # 限定責任の情報レント = 期待ボーナス pH*b* と努力費用 c の差 = c*pL/(pH-pL)。
    @test information_rent(pH, pL, c) == 1
    @test eu_high(pH, bstar, c) == information_rent(pH, pL, c)
    @test pH*bstar - c == information_rent(pH, pL, c)

    # V=10: H 誘引契約のプリンシパル利潤 3、first-best 4。利潤減 1 はエージェントへのレント
    # (移転) であり、H が誘引される限り総余剰は 3+1=4 で first-best と変わらない。
    @test profit_high_effort(pH, V, bstar) == 3
    @test first_best_profit(pH, V, c) == 4
    @test first_best_profit(pH, V, c) - profit_high_effort(pH, V, bstar) == information_rent(pH, pL, c)
    @test profit_high_effort(pH, V, bstar) + eu_high(pH, bstar, c) == first_best_profit(pH, V, c)
    @test profit_high_effort(pH, V, bstar) > profit_low_effort(pL, V)
    @test profit_low_effort(pL, V) == 5//2

    # pL=0 (低努力が必ず失敗) なら LL レントは消え、b*=c/pH、期待ボーナス=費用 c。
    @test information_rent(pH, 0//1, c) == 0
    @test ic_bonus(pH, 0//1, c) == c/pH

    # V=6: first-best では H が効率的 (pH*6-c=2 > pL*6=3/2)。しかし LL レントのため
    # H 誘引契約の利潤 pH(6-b*)=1 < L 受入 3/2 となり、プリンシパルは L を選ぶ。
    # これは移転ではなく実際の非効率: first-best H 余剰 2 と実現される L 余剰 3/2 の差 1/2 が DWL。
    V6 = 6
    fbH6 = first_best_profit(pH, V6, c)
    low6 = profit_low_effort(pL, V6)
    contractH6 = profit_high_effort(pH, V6, bstar)
    @test fbH6 == 2
    @test low6 == 3//2
    @test fbH6 > low6                 # H が first-best では効率的
    @test contractH6 == 1
    @test contractH6 < low6           # だがモラルハザード下ではプリンシパルは L を選ぶ
    @test fbH6 - low6 == 1//2         # 放棄された H の純便益 = DWL

    @printf("Moral hazard: pH=%s pL=%s c=%s -> IC bonus b*=%s, LL rent=%s; V=10 H contract profit 3 vs FB 4 (rent is a transfer, total surplus 4); V=6 FB-H efficient (2>3/2) but H contract 1<3/2 so L chosen, DWL=1/2\n",
            string(pH), string(pL), string(c), string(bstar), string(information_rent(pH,pL,c)))
end
