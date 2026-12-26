# julia --startup-file=no experiments/covered_interest_parity.jl
# Covered Interest Parity (CIP) / FX 先渡無裁定の exact core。
# 自国 r_d, 外国 r_f, 直物 S (自国通貨/外国通貨), 先渡 F:
#   F/S = (1+r_d)^T / (1+r_f)^T,   T=1 なら F = S (1+r_d)/(1+r_f)。
# 市場先渡 F_mkt が理論 F から外れると、現物・先渡・両通貨金利を組む cash-and-carry
# 裁定で乖離 |F_mkt-F| が無リスク利益になる。単一資産の cost-of-carry
# (forward_cost_of_carry.jl: F=S(1+r)^T) の FX 2 通貨版で、put-call parity
# (put_call_parity.jl)・binomial 複製と並ぶ無裁定デリバティブ基礎。
using Test, Printf

cip_forward(S, rd, rf, T=1) = S * (1+rd)^T / (1+rf)^T
cip_arb_profit(F_mkt, S, rd, rf, T=1) = abs(F_mkt - cip_forward(S, rd, rf, T))

@testset "Covered interest parity: FX forward no-arbitrage" begin
    # S=110, r_d=1/5 (20%), r_f=1/10 (10%), T=1:
    # (6/5)/(11/10)=12/11, F=110*12/11=120。
    S, rd, rf = 110, 1//5, 1//10
    F = cip_forward(S, rd, rf)
    @test (1+rd) == 6//5
    @test (1+rf) == 11//10
    @test F == 120
    @test F/S == 12//11
    @test (1+rd)/(1+rf) == 12//11

    # 金利差ゼロなら F=S。
    @test cip_forward(100, 1//20, 1//20) == 100

    # r_d>r_f で自国通貨先渡はプレミアム (F>S)。
    @test F > S

    # フェアな市場先渡では裁定利益 0。
    @test cip_arb_profit(120, S, rd, rf) == 0

    # 割高先渡 125: 先渡売り cash-and-carry で 125-120=5。割安 116: reverse で 120-116=4。
    @test cip_arb_profit(125, S, rd, rf) == 5
    @test cip_arb_profit(116, S, rd, rf) == 4
    @test cip_arb_profit(125, S, rd, rf) > 0

    # T=2 複利: F=110*(6/5)^2/(11/10)^2 = 110*(36/25)/(121/100) = 110*144/121 = 15840/121?
    # 110*144/121 = (110/121)*144 = (10/11)*144 = 1440/11。Rational で厳密。
    F2 = cip_forward(S, rd, rf, 2)
    @test F2 == 1440//11
    @test F2 > F   # 複利で金利差の効果は T で拡大

    @printf("CIP: S=%s rd=%s rf=%s -> F=S(1+rd)/(1+rf)=%s (F/S=%s); F_mkt=125 arb=%s, 116 arb=%s; zero-rate-diff F=S\n",
            string(S), string(rd), string(rf), string(F), string(F/S),
            string(cip_arb_profit(125,S,rd,rf)), string(cip_arb_profit(116,S,rd,rf)))
end
