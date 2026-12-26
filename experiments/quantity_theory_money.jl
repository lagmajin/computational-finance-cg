# julia --startup-file=no experiments/quantity_theory_money.jl
# 貨幣数量説・交換方程式 MV=PY exact core。
# M 貨幣量, V 流通速度, P 物価水準, Y 実質产出。名目支出 MV = 名目 GDP PY は事後的な恒等式。
# 成長率は加法近似 gM+gV≈π+gY ではなく厳密な乗法形 (1+gM)(1+gV)=(1+π)(1+gY)。
# money_multiplier (ベース→信用創造)・fisher_equation/taylor_rule (金利・インフレ) とは別の、
# 貨幣量と名目支出・物価の長期的比例関係。CIP/為替や Gordon の名目キャッシュフローとも接続。
using Test, Printf

quantity_identity(M, V, P, Y) = M*V == P*Y
price_level(M, V, Y) = (M*V)//Y
growth_exact(gM, gV, infl, gY) = (1+gM)*(1+gV) == (1+infl)*(1+gY)

@testset "Quantity theory MV=PY: exchange equation and exact growth form" begin
    # 基準: M=100, V=5, P=2, Y=250 -> MV=500=PY。
    M, V, P, Y = 100, 5, 2, 250
    @test quantity_identity(M, V, P, Y)
    @test price_level(M, V, Y) == 2

    # V,Y 一定なら M +10% は P +10% (古典的比例)。
    M2 = 110
    P2 = price_level(M2, V, Y)
    @test P2 == 11//5
    @test (P2 - P)//P == 1//10
    @test growth_exact(1//10, 0//1, 1//10, 0//1)

    # 実質成長 gY=10%, 速度一定, 貨幣増 gM=10% なら物価は変わらない (π=0)。
    Y2 = 275
    P2b = price_level(M2, V, Y2)
    @test P2b == 2
    @test growth_exact(1//10, 0//1, 0//1, 1//10)

    # 速度上昇も名目支出を拡大: V 5->6 (+1/5), M,Y 一定で P 2->12/5 (+1/5)。
    P3 = price_level(M, 6, Y)
    @test P3 == 12//5
    @test (P3 - P)//P == 1//5
    @test growth_exact(0//1, 1//5, 1//5, 0//1)

    @printf("Quantity theory: base %s*%s=%s*%s; M +10%% with V,Y fixed -> P=%s (+1/10); exact growth identity (1+gM)(1+gV)=(1+pi)(1+gY)\n",
            string(M), string(V), string(P), string(Y), string(P2))
end
