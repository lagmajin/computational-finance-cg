# julia --startup-file=no experiments/ricardian_trade.jl
# Ricardo 比較優位・貿易利益の exact core (国際貿易の古典)。
# 2 国 2 財・単位労働投入 a_LC, a_LW。機会費用 (他財/自財) が低い財に比較優位。
# 絶対優位 (両財で少ない労働) があっても比較優位は両国に存在し、貿易は両者に利益を与える。
# EOQ/newsvendor の OR 最適化・Cobb-Douglas のミクロ選択と並ぶ古典経済学の輸入。
using Test, Printf

# 布 1 単位の機会費用 (ワイン単位) = a_LC/a_LW; ワインは逆数。
opp_cost_cloth(aC, aW) = aC // aW
opp_cost_wine(aC, aW) = aW // aC

@testset "Ricardian trade: comparative advantage and terms of trade" begin
    # 古典的な England/Portugal 風の数値 (労働時間/単位)。
    # Home:    布 100, ワイン 120。  Foreign: 布 90, ワイン 80。
    aC_H, aW_H = 100, 120
    aC_F, aW_F = 90, 80

    # Foreign は両財で絶対優位 (90<100, 80<120) だが、比較優位は別。
    @test aC_F < aC_H && aW_F < aW_H

    # 機会費用 (Rational)。
    oc_cloth_H = opp_cost_cloth(aC_H, aW_H)   # 100/120 = 5/6 ワイン/布
    oc_wine_H  = opp_cost_wine(aC_H, aW_H)    # 6/5 布/ワイン
    oc_cloth_F = opp_cost_cloth(aC_F, aW_F)   # 90/80 = 9/8
    oc_wine_F  = opp_cost_wine(aC_F, aW_F)    # 8/9
    @test oc_cloth_H == 5//6
    @test oc_wine_H == 6//5
    @test oc_cloth_F == 9//8
    @test oc_wine_F == 8//9

    # 布の機会費用: Home 5/6 < Foreign 9/8 -> Home は布に比較優位。
    @test oc_cloth_H < oc_cloth_F
    # ワイン: Foreign 8/9 < Home 6/5 -> Foreign はワインに比較優位。
    @test oc_wine_F < oc_wine_H

    # 貿易条件 (布 1 と交換するワイン量) は両国の自給機会費用の間: (5/6, 9/8)。
    # 1 布 = 1 ワインはこの区間内で、両国が特化・交換する誘因を与える。
    lo, hi = oc_cloth_H, oc_cloth_F
    @test lo < 1 < hi
    terms = 1
    @test lo < terms < hi

    # 特化パターン: Home=布, Foreign=ワイン (比較優位に従う)。
    # 交換比率が区間内なら両国とも自給より多くの消費可能性を得る (貿易利益)。
    @printf("Ricardo: Home opp cloth=%s wine=%s; Foreign cloth=%s wine=%s; Home comp-adv cloth (5/6<9/8), Foreign wine (8/9<6/5); terms 1 wine/cloth in (%s,%s)\n",
            string(oc_cloth_H), string(oc_wine_H), string(oc_cloth_F), string(oc_wine_F),
            string(lo), string(hi))
end
