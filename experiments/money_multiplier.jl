# julia --startup-file=no experiments/money_multiplier.jl
# 貨幣乗数と部分準備銀行の信用創造 exact core。
# マネタリーベース B = C + R (現金 C + 準備 R)、マネーストック M = C + D (現金 + 預金 D)。
# 行動比率: c=C/D (家計の現金/預金), rr=所要準備率, e=超過準備率 (銀行の準備/預金)。
#   C=cD, R=(rr+e)D より B=(c+rr+e)D, M=(1+c)D。
#   したがって預金・貨幣乗数 m=M/B=(1+c)/(c+rr+e)。
# 単純な教科書版 (c=e=0) は m=1/rr。準備・現金漏れ・超過準備は乗数を下げる。
# fisher_equation / taylor_rule / 数量説 (MV=PY) の金融政策・インフレ接続、
# 部分準備という信用創造は bank run / Diamond-Dybvig の流動性変換と表裏。
using Test, Printf

simple_money_multiplier(rr) = 1/rr
money_multiplier(rr, c, e) = (1+c)/(c+rr+e)
deposits(B, rr, c, e) = B/(c+rr+e)
currency_held(D, c) = c*D
reserves_held(D, rr, e) = (rr+e)*D
money_supply(B, rr, c, e) = money_multiplier(rr, c, e)*B

@testset "Money multiplier: base, reserves, currency drain, credit creation" begin
    rr, c, e, B = 1//5, 1//10, 1//20, 100//1

    # 単純教科書乗数 (c=e=0): 1/rr=5。
    @test simple_money_multiplier(rr) == 5
    @test money_multiplier(rr, 0//1, 0//1) == 1/rr

    # 現金漏れ c と超過準備 e を含む一般乗数: m=(11/10)/(7/20)=22/7 < 5。
    m = money_multiplier(rr, c, e)
    @test m == 22//7
    @test m < simple_money_multiplier(rr)
    @test m > 1

    # ベース B=100 のバランスシート: D=B/(c+rr+e)=2000/7, C=cD=200/7, R=(rr+e)D=500/7。
    D = deposits(B, rr, c, e)
    C = currency_held(D, c)
    R = reserves_held(D, rr, e)
    @test D == 2000//7
    @test C == 200//7
    @test R == 500//7
    @test C + D == money_supply(B, rr, c, e) == m*B == 2200//7   # M=C+D=mB
    @test C + R == B                                              # B=C+R

    # 所要準備率 rr の上昇は乗数を下げる: rr=1/5 ->22/7, rr=1/4 ->11/4。
    @test money_multiplier(1//4, c, e) == 11//4
    @test money_multiplier(rr, c, e) > money_multiplier(1//4, c, e)

    # 現金選好 c の上昇 (家計がより現金を保有) も乗数を下げる: c=1/5 ->8/3。
    @test money_multiplier(rr, 1//5, e) == 8//3
    @test money_multiplier(rr, 1//10, e) > money_multiplier(rr, 1//5, e)

    # 超過準備 e の増加 (銀行が貸出を絞る/中銀に積む) も乗数を下げる: e=1/10 ->11/4。
    @test money_multiplier(rr, c, 1//10) == 11//4
    @test money_multiplier(rr, c, e) > money_multiplier(rr, c, 1//10)

    # c=e=0 では一般式は 1/rr に一致 (rr=1/5,1/4,1/3)。
    for r in (1//5, 1//4, 1//3)
        @test money_multiplier(r, 0//1, 0//1) == simple_money_multiplier(r)
    end

    @printf("Money multiplier: rr=%s c=%s e=%s -> simple 1/rr=%s, general m=(1+c)/(c+rr+e)=%s; B=%s gives D=%s C=%s R=%s M=%s; higher rr/c/e all reduce m\n",
            string(rr), string(c), string(e), string(simple_money_multiplier(rr)),
            string(m), string(B), string(D), string(C), string(R), string(C+D))
end
