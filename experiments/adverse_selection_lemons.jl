# julia --startup-file=no experiments/adverse_selection_lemons.jl
# Akerlof の lemons (不確実な品質・逆選択) 市場崩壊の exact core。
# 売り手は品質 (peach/lemon) を知るが買い手は知らない。買い手は平均品質に期待値を払うが、
# 良質売り手の留保価格を下回ると良質品が退出し、平均品質がさらに下がる death spiral。
# winner's curse / 共通価値オークション (auction_revenue_equivalence.jl)・選択/FDR
# (selection_bias_fdr.jl)・適応パイロット選択と同じ「情報の非対称と選択バイアス」の古典。
using Test, Printf

expected_buyer_value(frac_high, vb_high, vb_low) =
    frac_high*vb_high + (1-frac_high)*vb_low
seller_willing(offer, reservation) = offer >= reservation

@testset "Akerlof lemons: pooled offer drives high quality out, market unravels" begin
    # peach(高品質): 売り手評価 100, 買い手評価 120 (取引の余剰 20)。
    # lemon(低品質): 売り手 40, 買い手 60 (余剰 20)。高/低 各 1/2。
    vs_h, vb_h = 100, 120
    vs_l, vb_l = 40, 60
    λ = 1//2

    # 情報対称なら両品質とも価格帯が重なり取引される (100<120, 40<60)。
    @test vs_h < vb_h
    @test vs_l < vb_l

    # 買い手が平均品質に払える額 = (1/2)120+(1/2)60 = 90。
    pooled = expected_buyer_value(λ, vb_h, vb_l)
    @test pooled == 90

    # 90 < 高品質売り手の留保 100 -> peach は退出; lemon 売り手 (40) は応じる。
    @test !seller_willing(pooled, vs_h)
    @test seller_willing(pooled, vs_l)

    # 高品質退出後は lemon のみ。買い手 WTP=60、lemon は 60>=40 で取引、余剰 20。
    post_exit_value = vb_l
    @test post_exit_value == 60
    @test seller_willing(post_exit_value, vs_l)
    @test post_exit_value - vs_l == 20
    # 高品質の取引余剰 120-100=20 は失われる (市場崩壊の厚生損失)。
    @test vb_h - vs_h == 20

    # 高品質割合 λ が十分高ければ pooled 価格が留保を上回り崩壊しない。
    # 閾値 λ*120+(1-λ)*60 >= 100 -> 60+60λ >=100 -> λ>=2/3。
    λcrit = 2//3
    @test expected_buyer_value(λcrit, vb_h, vb_l) == vs_h   # 閾値で無差別
    @test expected_buyer_value(3//4, vb_h, vb_l) > vs_h     # 高 λ では高品質も参加
    @test expected_buyer_value(1//2, vb_h, vb_l) < vs_h     # λ=1/2 では崩壊

    @printf("Lemons: lambda=1/2 pooled buyer value=%s < high seller reservation=%s -> peaches exit; only lemons trade at %s (surplus %s), lost high surplus %s; unravel threshold lambda>=%s\n",
            string(pooled), string(vs_h), string(post_exit_value),
            string(post_exit_value-vs_l), string(vb_h-vs_h), string(λcrit))
end
