# julia --startup-file=no experiments/put_call_parity.jl
# Put-Call parity / 転換・反転裁定の exact core（デリバティブの無裁定価格関係）。
# ヨーロピアン C/P、権利価格 K、満期 T、配当なし・離散複利 r:
#   C - P = S - PV(K),  PV(K)=K/(1+r)^T。
# 市場の (C-P) がこれから外れると conversion/reversal で満期にリスクレス利益が確定する。
# binomial_replication_rn.jl の複製・リスク中立と並ぶデリバティブの基本裁定。
using Test, Printf

pv_strike(K, r, T) = K / (1 + r)^T
parity_diff(S, K, r, T) = S - pv_strike(K, r, T)

# 市場の C_mkt-P_mkt と理論差の乖離 = 転換/反転でロックされる裁定利益（絶対値）。
arbitrage_profit(C_mkt, P_mkt, S, K, r, T) =
    abs((C_mkt - P_mkt) - parity_diff(S, K, r, T))

@testset "Put-call parity and conversion/reversal arbitrage" begin
    # 1) r=0: PV(K)=K, parity C-P=S-K。ATM S=K=100 なら C=P。
    S0, K0, r0, T0 = 100, 90, 0//1, 1
    @test pv_strike(K0, r0, T0) == 90
    @test parity_diff(S0, K0, r0, T0) == 10
    P0, C0 = 5, 15                       # C-P=10 でフェア
    @test C0 - P0 == parity_diff(S0, K0, r0, T0)
    @test arbitrage_profit(C0, P0, S0, K0, r0, T0) == 0

    # ATM S=K, r=0: C-P=0。
    @test parity_diff(100, 100, r0, T0) == 0

    # 2) 離散複利 r=1/4, T=1, S=K=100: PV=80, parity C-P=20。
    S, K, r, T = 100, 100, 1//4, 1
    @test pv_strike(K, r, T) == 80
    @test parity_diff(S, K, r, T) == 20
    Pf, Cf = 5, 25                        # フェアな組 (C-P=20)
    @test Cf - Pf == 20
    @test arbitrage_profit(Cf, Pf, S, K, r, T) == 0

    # 3) 裁定: C-P が理論 20 から外れると乖離分がリスクレス利益。
    #    割高 call (28-5=23): 転換で 3、割安 (22-5=17): 反転で 3。
    @test arbitrage_profit(28, 5, S, K, r, T) == 3
    @test arbitrage_profit(22, 5, S, K, r, T) == 3
    @test arbitrage_profit(28, 5, S, K, r, T) > 0

    # 4) PV は r・T で減少し、C-P=S-PV はその分増える（キャリー/金利の影響）。
    @test pv_strike(100, 1//4, 1) == 80
    @test pv_strike(100, 1//4, 2) == 64   # 100/(5/4)^2 = 100*16/25
    @test pv_strike(100, 1//4, 2) < pv_strike(100, 1//4, 1) < pv_strike(100, 0, 1)
    @test parity_diff(100, 100, 1//4, 2) > parity_diff(100, 100, 1//4, 1)

    @printf("Put-call parity: S=%s K=%s r=%s T=%s PV(K)=%s C-P=%s; fair C=%s P=%s; arb profit if quoted 28/5 = %s\n",
            string(S), string(K), string(r), T, string(pv_strike(K,r,T)),
            string(parity_diff(S,K,r,T)), string(Cf), string(Pf),
            string(arbitrage_profit(28,5,S,K,r,T)))
end
