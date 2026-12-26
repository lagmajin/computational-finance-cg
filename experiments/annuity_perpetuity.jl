# julia --startup-file=no experiments/annuity_perpetuity.jl
# 年金・永久債の現在価値 (TVM) exact core。
# 期間割引率 r、割引因子 v=1/(1+r)、支払 C。
#   永久債 PV=C/r;  n 期年金 PV=C(1-v^n)/r = C(v+...+v^n)。
# 年金 = 永久債 - n 期後から始まる繰延永久債 v^n*(C/r)。
# gordon_growth_ddm (成長する永久債)・coupon_bond_duration (債券クーポン)・wacc_capital_cost・
# forward_cost_of_carry と接続する基本的貨幣の時間価値。債券/株式の特定商品ではなく一般の年金・ローン。
using Test, Printf

discount_factor(r) = 1/(1+r)
perpetuity_pv(C, r) = C/r
annuity_pv(C, r, n) = C*(1 - discount_factor(r)^n)/r

@testset "Annuity and perpetuity: exact present values and deferred identity" begin
    r = 1//10                 # 10%
    v = discount_factor(r)
    @test v == 10//11

    # 永久債 C/r = 10。
    @test perpetuity_pv(1, r) == 10

    # 1 期年金 = 1/(1+r)=v。
    @test annuity_pv(1, r, 1) == v

    # 2 期年金 v+v^2 = 10/11+100/121 = 210/121。
    @test annuity_pv(1, r, 2) == 210//121

    # 年金 = 永久債 (1-v^n) と同じ。
    for n in (1, 2, 3, 5)
        @test annuity_pv(1, r, n) == perpetuity_pv(1, r)*(1 - v^n)
        # 年金 + 繰延永久債 = 永久債。
        @test annuity_pv(1, r, n) + v^n*perpetuity_pv(1, r) == perpetuity_pv(1, r)
    end

    # 有限年金は永久債より小さく、n 増で永久債に近づく (小 n で exact Rational/Int64 範囲)。
    @test annuity_pv(1, r, 2) < perpetuity_pv(1, r)
    @test annuity_pv(1, r, 5) > annuity_pv(1, r, 2)

    @printf("TVM: r=%s v=%s perpetuity=%s; annuity n=1 %s, n=2 %s; annuity + deferred perpetuity = perpetuity\n",
            string(r), string(v), string(perpetuity_pv(1,r)),
            string(annuity_pv(1,r,1)), string(annuity_pv(1,r,2)))
end
