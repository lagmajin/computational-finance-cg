# julia --startup-file=no experiments/knapsack_01.jl
# 0/1 ナップサック exact core (組合せ最適化)。
# 各アイテムは重量 w_i・価値 v_i、容量 W。分割不可で各1回。全部分集合を bitmask 列挙し
# 重量≤W の最大価値を求める (小 n の exact 検証用; 大 n は DP/FPTAS)。
# neyman_optimal_allocation / pilot 予算・EOQ/newsvendor (資源・在庫配分)・max_flow_min_cut
# (組合せ OR) と接続。MC のサンプル/計算予算を離散アイテムへ配分する問題の単純な類比。
using Test, Printf

function knapsack_opt(wts, vals, W)
    n = length(wts)
    best = 0
    for mask in 0:(1<<n)-1
        tw = 0; tv = 0
        for i in 1:n
            if (mask >> (i-1)) & 1 == 1
                tw += wts[i]
                tv += vals[i]
            end
        end
        if tw <= W && tv > best
            best = tv
        end
    end
    return best
end

@testset "0/1 knapsack: exhaustive subset optimum" begin
    wts = [1, 2, 3]
    vals = [1, 3, 4]

    # W=5: {2,3} 重量5 価値7 が最適 ({1,3}=5, {1,2}=4, 全て w6>5)。
    @test knapsack_opt(wts, vals, 5) == 7
    # W=3: {3} 価値4 または {1,2} 価値4。
    @test knapsack_opt(wts, vals, 3) == 4
    # 容量 0 は空集合のみ。
    @test knapsack_opt(wts, vals, 0) == 0
    # 全重量 6 <= W=10 なら全アイテム価値 8。
    @test knapsack_opt(wts, vals, 10) == sum(vals)

    # より大きい例でも実行可能解の価値は総価値以下・重量は容量以下 (列挙が最適を返す健全性)。
    w2 = [2, 3, 4, 5]; v2 = [3, 4, 5, 6]; W2 = 8
    opt = knapsack_opt(w2, v2, W2)
    @test 0 <= opt <= sum(v2)
    @test opt >= maximum(v2)   # 単品は必ず実行可能なので最適は最大単品価値以上

    @printf("Knapsack: items w=%s v=%s W=5 optimum=%s; W=0 ->0, W>=total ->%s; n=4 W=8 opt=%s (exhaustive bitmask)\n",
            string(wts), string(vals), string(knapsack_opt(wts,vals,5)),
            string(sum(vals)), string(opt))
end
