# julia --startup-file=no experiments/price_controls.jl
# 価格規制 (価格上限 ceiling / 下限 floor) の exact core。
# 線形 需要 P=10-Q (MB)、供給 P=2+Q (MC)。自由均衡は 10-Q=2+Q -> Qe=4, Pe=6。
# 上限 Pc<Pe: 供給 Qs=Pc-2、需要 Qd=10-Pc で Qd>Qs の品不足、取引は Qs に制限、DWL 三角損失。
# 下限 Pf>Pe: 需要 Qd=10-Pf、供給 Qs=Pf-2 で Qs>Qd の供給過剰、取引は Qd に制限、同様の DWL。
# tax_incidence (税楔・税収)・pigouvian_tax (外部性内部化)・monopoly_dwl (市場力) と違い、
# 法的な価格帽/支持価格と数量制限による厚生損失。需要・供給の価格弾力性は price_elasticity 参照。
using Test, Printf

demand_price(q) = 10 - q          # MB
supply_price(q) = 2 + q          # MC
qd_at(price) = 10 - price
qs_at(price) = price - 2
dwl_triangle(qe, qtr) = 1//2 * (qe - qtr) * (demand_price(qtr) - supply_price(qtr))

@testset "Price controls: ceiling shortage, floor surplus, and deadweight loss" begin
    # 自由均衡 Qe=4, Pe=6。
    Qe, Pe = 4, 6
    @test demand_price(Qe) == Pe
    @test supply_price(Qe) == Pe

    # 価格上限 Pc=4 (<6): 供給 2, 需要 6, 品不足 4, 取引 2, DWL=4。
    Pc = 4
    Qs_c = qs_at(Pc)
    Qd_c = qd_at(Pc)
    @test Qs_c == 2
    @test Qd_c == 6
    @test Qd_c - Qs_c == 4            # 品不足
    traded_c = min(Qs_c, Qd_c)
    @test traded_c == 2
    @test dwl_triangle(Qe, traded_c) == 4

    # 価格下限 Pf=8 (>6): 需要 2, 供給 6, 供給過剰 4, 取引 2, DWL=4。
    Pf = 8
    Qd_f = qd_at(Pf)
    Qs_f = qs_at(Pf)
    @test Qd_f == 2
    @test Qs_f == 6
    @test Qs_f - Qd_f == 4            # 供給過剰
    traded_f = min(Qs_f, Qd_f)
    @test traded_f == 2
    @test dwl_triangle(Qe, traded_f) == 4

    # 規制が均衡価格に沿うなら数量制限は発生しない (Pc>=Pe は非拘束、Pf<=Pe は非拘束)。
    @test qs_at(Pe) == Qe
    @test qd_at(Pe) == Qe

    @printf("Price controls: free eq Q=%s P=%s; ceiling %s -> shortage %s traded %s DWL=%s; floor %s -> surplus %s traded %s DWL=%s\n",
            string(Qe), string(Pe), string(Pc), string(Qd_c-Qs_c), string(traded_c),
            string(dwl_triangle(Qe,traded_c)), string(Pf), string(Qs_f-Qd_f),
            string(traded_f), string(dwl_triangle(Qe,traded_f)))
end
