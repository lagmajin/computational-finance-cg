# julia --startup-file=no experiments/coupon_bond_duration.jl
# クーポン債の Macaulay/修正 duration の exact core。
# bond_duration_convexity.jl がゼロクーポン P=F/(1+y)^n の Taylor 感度を扱ったのに対し、
# ここは複数キャッシュフロー (クーポン C + 額面 F) の加重平均回収期間 = Macaulay D を
# 一般定義 Σ t PV(CF_t)/P で計算する。債券 immunization の古典。
# ゼロクーポンでは D_mac=n (bond_duration_convexity の D=n/(1+y) は修正 duration)。
using Test, Printf

bond_price(F, C, n, y) =
    sum((t < n ? C : C + F) / (1+y)^t for t in 1:n)

function macaulay_duration(F, C, n, y)
    P = bond_price(F, C, n, y)
    num = sum(t * (t < n ? C : C + F) / (1+y)^t for t in 1:n)
    return num / P, P
end

modified_duration(D_mac, y) = D_mac / (1+y)

@testset "Coupon bond Macaulay duration: weighted average cashflow time" begin
    F, n = 100, 2

    # y=0, クーポン C=10: CF1=10, CF2=110, P=120。D=(10+220)/120=23/12。
    y0, C = 0//1, 10
    P0 = bond_price(F, C, n, y0)
    @test P0 == 120
    D0, Pp = macaulay_duration(F, C, n, y0)
    @test Pp == P0
    @test D0 == 23//12
    @test modified_duration(D0, y0) == 23//12   # y=0 では Macaulay=修正

    # ゼロクーポン C=0, y=0: P=100, D=2=n。
    Pz = bond_price(F, 0, n, y0)
    Dz, _ = macaulay_duration(F, 0, n, y0)
    @test Pz == 100
    @test Dz == 2

    # 非ゼロ利回り y=1/4 のゼロクーポン: PV=100/(5/4)^2=64, D は単一 CF なので n=2 のまま。
    y1 = 1//4
    Pz1 = bond_price(F, 0, n, y1)
    Dz1, _ = macaulay_duration(F, 0, n, y1)
    @test Pz1 == 64
    @test Dz1 == 2
    @test modified_duration(Dz1, y1) == 8//5     # 2/(5/4)

    # クーポンがあると Macaulay D は n 未満 (早期キャッシュフローで加重平均が短縮)。
    @test D0 < n
    @test D0 > 1

    # Float 現実スケール y=5%, C=10, F=100, n=2: P≈109.30, D≈1.913, 修正 < Macaulay。
    Pf = bond_price(100.0, 10.0, 2, 0.05)
    Df, _ = macaulay_duration(100.0, 10.0, 2, 0.05)
    @test isapprox(Pf, 109.297; atol=0.01)
    @test isapprox(Df, 1.913; atol=0.01)
    @test modified_duration(Df, 0.05) < Df

    @printf("Coupon duration: F=%s C=%s n=%s y=0 P=%s D_mac=%s (zero-coupon D=%s); y=25%% zero P=%s D=%s mod=%s; y=5%% P=%.2f D=%.3f\n",
            string(F), string(C), string(n), string(P0), string(D0), string(Dz),
            string(Pz1), string(Dz1), string(modified_duration(Dz1,y1)), Pf, Df)
end
