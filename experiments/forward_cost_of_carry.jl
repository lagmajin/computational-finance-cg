# julia --startup-file=no experiments/forward_cost_of_carry.jl
# 先渡/先物の cost-of-carry 無裁定パリティ F = S(1+r)^T (離散・所得/利回りなし) の exact core。
# 現物 S を借りて買い、先渡を売る cash-and-carry で F>S(1+r)^T なら F-S(1+r)^T の無リスク利益、
# 逆なら reverse carry で S(1+r)^T-F。put_call_parity.jl (オプション)・binomial_replication_rn.jl
# (複製) と並ぶデリバティブ無裁定の基本。連続版は F=S e^{(r-q)T} (q=配当/便利利回り)。
using Test, Printf

forward_no_arb(S, r, T) = S * (1 + r)^T
carry_arb_profit(F_mkt, S, r, T) = abs(F_mkt - forward_no_arb(S, r, T))

@testset "Forward cost-of-carry parity and cash-and-carry arbitrage" begin
    S, r, T = 100, 1//4, 1

    # 理論先渡価格: 100*(5/4)=125。
    F_th = forward_no_arb(S, r, T)
    @test F_th == 125

    # 無裁定なら裁定利益 0。
    @test carry_arb_profit(125, S, r, T) == 0

    # 割高先渡 130: cash-and-carry で 130-125=5。
    @test carry_arb_profit(130, S, r, T) == 5
    # 割安先渡 118: reverse carry で 125-118=7。
    @test carry_arb_profit(118, S, r, T) == 7

    # r=0 なら F=S (キャリーなし)。
    @test forward_no_arb(100, 0, 1) == 100

    # 複利 T=2: 100*(5/4)^2 = 100*25/16 = 625/4。
    @test forward_no_arb(100, 1//4, 2) == 625//4

    # r・T について単調増加 (キャリーコスト)。
    @test forward_no_arb(100, 1//20, 1) < forward_no_arb(100, 1//4, 1)
    @test forward_no_arb(100, 1//4, 1) < forward_no_arb(100, 1//4, 2)

    # 現物 S に比例。
    @test forward_no_arb(200, 1//4, 1) == 250

    @printf("Cost-of-carry: S=%s r=%s T=%s F=S(1+r)^T=%s; F_mkt=130 arb=%s (cash-and-carry), 118 arb=%s (reverse); T=2 F=%s\n",
            string(S), string(r), string(T), string(F_th),
            string(carry_arb_profit(130,S,r,T)), string(carry_arb_profit(118,S,r,T)),
            string(forward_no_arb(100,1//4,2)))
end
