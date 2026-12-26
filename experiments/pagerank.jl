# julia --startup-file=no experiments/pagerank.jl
# PageRank (ダンピング付きランダムウォーク定常分布) exact core。
# 行確率行列 L (L[i,j]=i から j へのリンク確率)、テレポート J=1/n 一様、ダンピング α:
#   G = α L + (1-α) J  (各行和 1・全成分正)。定常行ベクトル stat は stat = stat G。
# 3 ノード例: 1->2; 2->1,3; 3->2。α=1/2 で対称性 1=3 を使うと stat=[5/18,4/9,5/18]。
# metropolis_hastings_detailed_balance (目標 π の連鎖を構成) と違い、PageRank は固定リンク行列の
# ランダムウォーク順位付け。max_flow のネットワーク、レンダリングの光輸送/パストレース Markov 連鎖、
# べき乗法/eigenvector とも接続する CS/ネットワーク古典。
using Test, Printf

pagerank_matrix(L, alpha) = alpha*L + (1-alpha)*fill(1//size(L,1), size(L,1), size(L,2))

@testset "PageRank: damped stochastic matrix and exact stationary ranking" begin
    # 3 nodes: 1->2; 2->1,3; 3->2 (row-stochastic)。
    L = [0//1 1//1 0//1;
         1//2 0//1 1//2;
         0//1 1//1 0//1]
    n = 3
    alpha = 1//2
    G = pagerank_matrix(L, alpha)

    # G は行確率的で全成分正 (テレポート)。
    @test size(G) == (n, n)
    @test all(x -> x > 0, G)
    for i in 1:n
        @test sum(G[i, :]) == 1
    end

    # 対称グラフ 1↔3、ハブ 2 が最高順位。定常分布は手計算 [5/18,4/9,5/18]。
    stat = [5//18 4//9 5//18]
    @test sum(stat) == 1
    @test stat*G == stat
    @test stat[1] == stat[3]
    @test stat[2] > stat[1]

    # α=0 では G=J (一様テレポートのみ)、定常は一様分布。
    G0 = pagerank_matrix(L, 0//1)
    J = fill(1//n, n, n)
    @test G0 == J
    u = fill(1//n, 1, n)
    @test u*G0 == u

    @printf("PageRank: alpha=%s G rows stochastic/positive; stationary stat=%s (hub node2 highest, 1=3); alpha=0 -> uniform %s\n",
            string(alpha), string(stat), string(u))
end
