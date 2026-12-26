# julia --startup-file=no experiments/engel_curve_elasticity.jl
# Engel 曲線と所得弾力性 exact core。
# 線形 Engel 曲線 Q=a+bI (I=所得, b>0)。所得弾力性 η_I=(dQ/dI)(I/Q)=bI/(a+bI)。
# a>0 の必需品的財は η<1 (所得が増えても消費シェア低下)、a=0 の同次的選好は η=1
# (Cobb-Douglas など、cobb_douglas_demand)、a<0 では閾値 I>-a/b 以上で η>1 の奢侈品的。
# price_elasticity_revenue の価格弾力性 (dQ/dP) とは別の所得側の弾力性。
using Test, Printf

engel_demand(a, b, I) = a + b*I
income_elasticity(a, b, I) = b*I / engel_demand(a, b, I)

@testset "Engel curve: income elasticity necessity / unit / luxury" begin
    b = 1//1

    # 必需品的: a=2, I=6 -> Q=8, η=6/8=3/4 <1。
    a_nec = 2//1
    I = 6//1
    Q_nec = engel_demand(a_nec, b, I)
    @test Q_nec == 8
    @test income_elasticity(a_nec, b, I) == 3//4
    @test income_elasticity(a_nec, b, I) < 1

    # 同次的/単位弾力: a=0, Q=bI, η=1 (Cobb-Douglas の所得比例)。
    a_hom = 0//1
    @test engel_demand(a_hom, b, I) == I
    @test income_elasticity(a_hom, b, I) == 1

    # 奢侈品的: a=-2 (閾値 I>2), I=6 -> Q=4, η=6/4=3/2 >1。
    a_lux = -2//1
    Q_lux = engel_demand(a_lux, b, I)
    @test Q_lux == 4
    @test Q_lux > 0
    @test income_elasticity(a_lux, b, I) == 3//2
    @test income_elasticity(a_lux, b, I) > 1

    # 必需品でも I→∞ で η は 1 に近づく (a>0 のもとで単調増)。
    η6 = income_elasticity(a_nec, b, 6//1)
    η100 = income_elasticity(a_nec, b, 100//1)
    @test η100 > η6
    @test η100 < 1

    @printf("Engel: Q=a+bI; necessity a=2,I=6 eta=%s (<1); homothetic a=0 eta=1; luxury a=-2,I=6 eta=%s (>1)\n",
            string(income_elasticity(a_nec,b,I)), string(income_elasticity(a_lux,b,I)))
end
