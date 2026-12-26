# julia --startup-file=no experiments/bloom_filter.jl
# Bloom filter (確率的集合データ構造) の偽陽性率 exact core。
# m ビット, k 個の独立 hash, n 個の要素を理想一様 hash で挿入。1 回の hash で特定ビットが
# 立たない確率は (m-1)/m。kn 回挿入後にそのビットが 0 のままの確率は ((m-1)/m)^{kn}、
# 1 に立っている確率 q=1-((m-1)/m)^{kn}。非加入要素の k ビットが全て 1 で偽陽性となる
# 標準的な理想モデル FP=q^k。
# birthday_collision/hashing・hamming (誤り検出/訂正)・reservoir/hypergeometric (抽出)、
# selection_bias_fdr やゼロヒット/テールフロアの稀な偽陽性と接続。偽陰性はないが hash 相関・
# 削除・飽和で実際の FP は変わる (q^k は query ビット独立の理想解析)。
using Test, Printf

bit_one_prob(m, k, n) = 1 - ((m-1)//m)^(k*n)
bloom_fp(m, k, n) = bit_one_prob(m, k, n)^k

@testset "Bloom filter: exact occupancy and false-positive monotonicity" begin
    # 小さい m,k,n で exact Rational。
    @test bloom_fp(2, 1, 1) == 1//2     # 1 hash/1 要素: 1/2 ビットが立ち query 一致
    @test bloom_fp(2, 1, 2) == 3//4     # 2 挿入でビットが立つ確率 1-(1/2)^2=3/4
    @test bloom_fp(4, 1, 1) == 1//4
    @test bloom_fp(3, 1, 1) == 1//3     # k=1 は占有ビット率そのもの

    # ビット増で FP 低下 (k=1,n=1)。
    @test bloom_fp(4, 1, 1) < bloom_fp(2, 1, 1)
    # 要素増で FP 上昇 (m=2,k=1)。
    @test bloom_fp(2, 1, 2) > bloom_fp(2, 1, 1)

    # 確率として [0,1]。
    for m in (2, 4, 8), k in (1, 2), n in (1, 2, 3)
        p = bloom_fp(m, k, n)
        @test 0 <= p <= 1
    end

    @printf("Bloom filter: FP=[1-((m-1)/m)^(kn)]^k ideal hashing; m=2,k=1,n=1 -> %s, n=2 -> %s, m=4,n=1 -> %s; more bits lower FP, more items raise it\n",
            string(bloom_fp(2,1,1)), string(bloom_fp(2,1,2)), string(bloom_fp(4,1,1)))
end
