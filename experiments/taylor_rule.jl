# julia --startup-file=no experiments/taylor_rule.jl
# Taylor ルール (金融政策の政策金利反応関数) の exact core。
#   i = r* + pi + a (pi - pi*) + b y
# r*=自然実質金利, pi=インフレ率, pi*=目標, y=産出ギャップ, a,b=反応係数。
# 中央銀行がインフレ・ギャップに応じて政策金利を調整する古典的マクロ金融則。
# Fisher 方程式 (fisher_equation.jl) の名目/実質対応、CAPM/WACC/Gordon の割引率・金利と接続。
using Test, Printf

taylor_rate(rstar, pi, pistar, a, b, y) =
    rstar + pi + a*(pi - pistar) + b*y

@testset "Taylor rule: policy rate response to inflation and gap" begin
    # r*=2%, pi=3%, pi*=2%, a=b=1/2, y=1%。
    rstar, pi, pistar = 1//50, 3//100, 2//100
    a, b, y = 1//2, 1//2, 1//100

    # ギャップ: pi-pi*=1%, y=1%。
    @test pi - pistar == 1//100

    # i = 2/100 + 3/100 + (1/2)(1/100) + (1/2)(1/100) = 6/100 = 3/50。
    i = taylor_rate(rstar, pi, pistar, a, b, y)
    @test i == 3//50

    # 中立: インフレが目標 pi*=2% でギャップ y=0 なら i = r*+pi* = 1/25。
    i_neutral = taylor_rate(rstar, pistar, pistar, a, b, 0)
    @test i_neutral == rstar + pistar
    @test i_neutral == 1//25

    # インフレ超過・正のギャップは政策金利を引き上げる (a,b>0)。
    @test i > i_neutral
    @test taylor_rate(rstar, 4//100, pistar, a, b, y) > i   # 高インフレ
    @test taylor_rate(rstar, pi, pistar, a, b, 2//100) > i  # 高ギャップ

    # Taylor 原理: a>0 ならインフレ上昇時に名目金利がインフレ以上に反応する方向。
    @test a > 0

    @printf("Taylor rule: r*=%s pi=%s pi*=%s y=%s a=b=1/2 -> i=%s (neutral at target/gap0 = %s); hawkish response to inflation/gap\n",
            string(rstar), string(pi), string(pistar), string(y), string(i), string(i_neutral))
end
