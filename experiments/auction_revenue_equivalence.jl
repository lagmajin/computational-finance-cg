# julia --startup-file=no experiments/auction_revenue_equivalence.jl
# Vickrey(第2価格)入札と収益同等定理 (revenue equivalence) の exact core。
# 2 入札者・独立私的価値 V_i iid Uniform[0,1]:
#  - 第2価格: 真の価値を入札するのが支配戦略、勝者は2番目の入札=min(V1,V2) を支払う。
#  - 第1価格: 対称均衡入札 b(v)=v/2、勝者は max(V)/2 を支払う。
# どちらの期待収益も 1/3 で等しい (収益同等)。ゲーム理論/市場マイクロストラクチャの
# 古典的輸入で、入札・割当メカニズム (広告/リアルタイム入札、リソース割当オークション) の基礎。
using Test, Printf

# Uniform[0,1] の n 個の順序統計量 (昇順 k 番目) の平均 = k/(n+1)。
orderstat_mean_uniform(n, k) = k//(n+1)

@testset "Vickrey / first-price: truthful bidding and revenue equivalence" begin
    # 2 入札者: min=1/3 (第2価格収益), max=2/3。
    E_min = orderstat_mean_uniform(2, 1)
    E_max = orderstat_mean_uniform(2, 2)
    @test E_min == 1//3
    @test E_max == 2//3
    @test E_min + E_max == 1            # E[min+max]=E[V1+V2]=1

    # 第2価格 (Vickrey): 期待収益 = E[2番目の価値=min] = 1/3。
    revenue_second_price = E_min
    @test revenue_second_price == 1//3

    # 第1価格対称均衡 b(v)=v/2: 勝者は最高価値 max の入札 max/2 を支払う。
    # 期待収益 = E[max]/2 = (2/3)/2 = 1/3。
    first_price_shading = 1//2
    revenue_first_price = E_max * first_price_shading
    @test revenue_first_price == 1//3

    # 収益同等: 第1価格=第2価格 (2 入札者・対称・リスク中立・独立私的価値)。
    @test revenue_first_price == revenue_second_price

    # 入札者が増えると第2価格の収益は上がる: n=2 -> 1/3, n=3 -> 1/2 (2番目に高い=昇順2番目)。
    rev_n2 = orderstat_mean_uniform(2, 1)   # n=2 の2番目に高い = 昇順1番目
    rev_n3 = orderstat_mean_uniform(3, 2)   # n=3 の2番目に高い = 昇順2番目
    @test rev_n2 == 1//3
    @test rev_n3 == 1//2
    @test rev_n3 > rev_n2

    # 真実入札の支配性はコメントのみで機構: 第2価格では v より高く入れば v 超を払う危険、
    # 低く入れば正の余剰を得る勝機を失うため b=v が最適。数値 toy では収益の exact 値を検算。

    @printf("Auction: 2 bidders U[0,1] E[min]=%s E[max]=%s; second-price rev=%s; first-price b(v)=v/2 rev=(%s)/2=%s; revenue equivalent; n=3 second-highest=%s > 1/3\n",
            string(E_min), string(E_max), string(revenue_second_price),
            string(E_max), string(revenue_first_price), string(rev_n3))
end
