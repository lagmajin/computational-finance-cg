# julia --startup-file=no experiments/bond_duration_convexity.jl
# 債券の duration / convexity と Taylor 二次近似の exact core（固定収益の古典的感度分析）。
# 価格 P(y)=F/(1+y)^n（ゼロクーポン）の利回り y への1次・2次感度を、MC/CG の
# pathwise Greeks (greeks_pathwise_lrm.jl)・delta 法二次バイアス (delta_method_ratio.jl)・
# Jensen 凸性 (jensen_convexity_bias.jl)・MLMC 打ち切り残差と同じ「大きな摂動では
# 1次近似に凸性の系統誤差が乗る」構造として固定する。金融側は債券 immunization の古典。
using Test, Printf

zcb_price(F, n, y) = F / (1 + y)^n
zcb_dprice(F, n, y) = -n * F / (1 + y)^(n + 1)        # P'(y)
zcb_ddprice(F, n, y) = n*(n+1) * F / (1 + y)^(n + 2)  # P''(y)

modified_duration(n, y) = n / (1 + y)                 # -P'/P
convexity(n, y) = n*(n+1) / (1 + y)^2                 # P''/P

taylor_linear(P, D, dy) = P * (1 - D*dy)
taylor_second(P, D, C, dy) = P * (1 - D*dy + C*dy^2/2)

@testset "Bond duration/convexity and one-sided Taylor remainder" begin
    # 厳密 Rational toy: F=1, n=2, y0=0 -> P=1, D=2, C=6。
    F, n, y0 = 1, 2, 0//1
    P0 = zcb_price(F, n, y0)
    @test P0 == 1
    D = modified_duration(n, y0)
    C = convexity(n, y0)
    @test D == 2
    @test C == 6

    # 導関数の定義が D=-P'/P, C=P''/P と一致。
    @test zcb_dprice(F, n, y0) == -D * P0       # P' = -D P
    @test zcb_ddprice(F, n, y0) == C * P0       # P'' = C P

    # 非ゼロ利回り y=1 (toy): P=1/4, D=1, C=3/2。
    y1 = 1//1
    @test zcb_price(F, n, y1) == 1//4
    @test modified_duration(n, y1) == 1
    @test convexity(n, y1) == 3//2
    @test zcb_dprice(F, n, y1) == -1//4         # -2/(2^3)
    @test zcb_ddprice(F, n, y1) == 3//8         # 6/(2^4)

    # 小さな Δy=1/100: 1次 (duration) 近似は凸性のため真価格を下側に外す。
    dy = 1//100
    P_exact = zcb_price(F, n, dy)               # 1/(101/100)^2 = 10000/10201
    L = taylor_linear(P0, D, dy)                # 49/50
    S = taylor_second(P0, D, C, dy)              # 9803/10000
    @test P_exact == 10000//10201
    @test L == 49//50
    @test S == 9803//10000
    # 凸性: 真価格は tangent(1次近似) 以上 (Jensen)。
    @test P_exact > L
    # 2次追加で誤差は大幅に縮小する (|exact-S| < |exact-L|)。
    @test abs(P_exact - S) < abs(P_exact - L)
    # 2次 Taylor はこの小 Δy で真値の極近く (Float 参照ではなく Rational の大小で確認)。
    @test abs(P_exact - S) < 1//100000
    @test abs(P_exact - L) > 25//100000         # ~2.96e-4

    # 凸関数の tangent 下側性: 正の Δy グリッドで exact >= 1次近似。
    for y in (1//8, 1//4, 1//2, 1//10)
        P = zcb_price(F, n, y)
        lin = taylor_linear(P0, D, y)
        @test P >= lin
    end

    # 現実スケール Float 参考: y=5%, Δy=1bp で duration+convexity 近似は exact にほぼ一致。
    yf, dyf = 0.05, 1e-4
    Pf = 1/(1+yf)^n
    Df = n/(1+yf)
    Cf = n*(n+1)/(1+yf)^2
    Pnew_exact = 1/(1+yf+dyf)^n
    Pnew_approx = Pf*(1 - Df*dyf + 0.5*Cf*dyf^2)
    @test isapprox(Pnew_exact, Pnew_approx; atol=1e-10)
    @test isapprox(Df, 1.9047619; atol=1e-6)
    @test isapprox(Cf, 5.4421769; atol=1e-5)

    @printf("Duration/convexity: zero n=2 y0=0 P=%s D=%s C=%s; dy=.01 exact=%s linear=%s second=%s (convexity one-sided, 2nd-order closer); y=5%% D=%.3f C=%.3f\n",
            string(P0), string(D), string(C), string(P_exact), string(L), string(S), Df, Cf)
end
