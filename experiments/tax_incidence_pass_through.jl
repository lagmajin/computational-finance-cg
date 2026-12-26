# julia --startup-file=no experiments/tax_incidence_pass_through.jl
# 従量税の帰着 (tax incidence) と pass-through の exact core (公共経済学/ミクロ)。
# 線形 需要 P=a-bQ, 供給 P=c+dQ, 単位税 t で買い手価格 P_b と売り手受取 P_s の間に
# 楔 P_b-P_s=t。法定納税者とは無関係に、価格弾力性が帰着を決める:
#   買い手価格上昇 = [b/(b+d)] t,  売り手純価格低下 = [d/(b+d)] t。
# 独占 DWL (monopoly_dwl.jl, 市場力) や EOQ/newsvendor (OR 在庫) とは別の、競争市場の税分配。
using Test, Printf

equilibrium_Q(a, c, b, d, t=0) = (a - c - t) // (b + d)
demand_price(a, b, Q) = a - b*Q
supply_price(c, d, Q) = c + d*Q
buyer_pass_through(b, d) = b // (b + d)   # = Es/(Es+|Ed|) (弾力性形)
seller_share(b, d) = d // (b + d)

@testset "Tax incidence: wedge, pass-through, statutory vs economic" begin
    # a=10, c=2, b=d=1, t=2。
    a, c, b, d, t = 10, 2, 1, 1, 2

    # 税なし均衡: Q0=4, P0=6。
    Q0 = equilibrium_Q(a, c, b, d, 0)
    P0 = demand_price(a, b, Q0)
    @test Q0 == 4
    @test P0 == 6

    # 税後: Q_t=3, 買い手価格 7, 売り手純価格 5, 楔=2。
    Qt = equilibrium_Q(a, c, b, d, t)
    Pb = demand_price(a, b, Qt)
    Ps = supply_price(c, d, Qt)
    @test Qt == 3
    @test Pb == 7
    @test Ps == 5
    @test Pb - Ps == t

    # 価格変化: 買い手 +1, 売り手 -1 (対称 slopes で半分ずつ負担)。
    @test Pb - P0 == 1
    @test P0 - Ps == 1
    @test buyer_pass_through(b, d) == 1//2
    @test seller_share(b, d) == 1//2
    @test (Pb-P0) + (P0-Ps) == t

    # 税収 = t Q_t = 6。
    @test t*Qt == 6

    # 非対称: 需要が非弾力 (b=3, d=1) だと買い手負担が 3/4 に増える。
    @test buyer_pass_through(3, 1) == 3//4
    @test seller_share(3, 1) == 1//4
    # 供給が非弾力 (d 大) なら売り手が多く負担。
    @test buyer_pass_through(1, 3) == 1//4

    # 法定納税者 (売り手が納税) でも経済的帰着は slopes で決まり、P_b-P_s=t は不変。

    @printf("Tax incidence: a=%s c=%s b=%s d=%s t=%s; Q0=%s P0=%s -> Qt=%s Pb=%s Ps=%s; buyer +%s seller -%s (pass-through %s/%s)\n",
            string(a), string(c), string(b), string(d), string(t),
            string(Q0), string(P0), string(Qt), string(Pb), string(Ps),
            string(Pb-P0), string(P0-Ps), string(b), string(b+d))
end
