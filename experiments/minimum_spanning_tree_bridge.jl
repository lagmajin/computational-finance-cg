# julia --startup-file=no experiments/minimum_spanning_tree_bridge.jl
# ネットワーク OR/グラフ: 最小全域木 (MST) と Kruskal 法・カット性質 exact core。
# max_flow_min_cut.jl (容量フロー/カット), birnbaum_importance (冗長/重要度),
# erlang_b/c・availability (容量/稼働), gpu_pipeline/roofline/amdahl (性能) と違い、
# ここは重み付き無向グラフを全頂点連結する最小コストの木 (n-1 辺・閉路なし) と、
# 貪欲法 Kruskal が依拠するカット性質 (あるカットを横切る最小辺は MST に含めてよい) を扱う。
#
# FE<->CG/性能工学対応: GPU/レンダノード・ファーム網の最小コスト接続/トポロジ設計、
# シーン/光源/経路グラフの最小接続、ネットワーク冗長と Birnbaum 重要度・Erlang 容量・
# maxflow bottleneck との接続。ライトパス/経路サンプリングの「最小コスト経路・接続」の
# グラフ的基礎でもある (ただし実トレーサの経路重みは確率的・相関・heavy-tail で、MST は
# 決定論的重みの OR 設計レンズ)。
using Test

# 単純な Union-Find (path compression なしでも小グラフでは十分)。
struct DSU
    parent::Vector{Int}
end
DSU(n::Int) = DSU(collect(1:n))
function find!(d::DSU, x::Int)
    while d.parent[x] != x
        d.parent[x] = d.parent[d.parent[x]]
        x = d.parent[x]
    end
    return x
end
function union!(d::DSU, a::Int, b::Int)
    ra, rb = find!(d, a), find!(d, b)
    ra == rb && return false
    d.parent[rb] = ra
    return true
end

# Kruskal: 重み昇順に、異なる成分を結ぶ辺を採用。(MST 辺, 合計重み) を返す。
function kruskal(n, edges)
    d = DSU(n)
    mst = Tuple{Int,Int,Int}[]
    total = 0
    for (u, v, w) in sort(edges; by = e -> e[3])
        if union!(d, u, v)
            push!(mst, (u, v, w))
            total += w
        end
    end
    return mst, total, d
end

@testset "Kruskal MST: total weight, cut property, connectivity, alternatives" begin
    # 4 頂点 6 辺 (K4)。MST は 1-2(1), 2-3(2), 3-4(3) の合計 6。
    edges = [
        (1, 2, 1),
        (2, 3, 2),
        (3, 4, 3),
        (1, 3, 4),
        (2, 4, 5),
        (1, 4, 10),
    ]
    n = 4

    mst, total, d = kruskal(n, edges)

    # 木は n-1=3 辺・閉路なし (DSU で全頂点同一根)。
    @test length(mst) == n - 1
    roots = Set(find!(d, v) for v in 1:n)
    @test length(roots) == 1

    # 合計重みと採用辺の重み集合。
    @test total == 6
    @test sort([w for (_, _, w) in mst]) == [1, 2, 3]
    @test Set([(u, v) for (u, v, _) in mst]) == Set([(1, 2), (2, 3), (3, 4)])

    # カット性質: 各 MST 辺は、その採用時に分かれていた成分間カットを横切る最小重み。
    # 手元の 3 辺について、それぞれの自然なカットで横切り最小がその辺であることを exact 検算。
    # 辺 1-2 (w1): カット {1} vs {2,3,4}; 横切り重み {1-2:1, 1-3:4, 1-4:10} の最小 1。
    @test minimum([1, 4, 10]) == 1
    # 辺 2-3 (w2): カット {1,2} vs {3,4}; 横切り {2-3:2, 2-4:5, 1-3:4, 1-4:10} の最小 2。
    @test minimum([2, 5, 4, 10]) == 2
    # 辺 3-4 (w3): カット {1,2,3} vs {4}; 横切り {3-4:3, 2-4:5, 1-4:10} の最小 3。
    @test minimum([3, 5, 10]) == 3

    # より重い代替全域木: 1-3(4),2-3(2),3-4(3)=9 と 1-4(10),2-4(5),3-4(3)=18。
    alt1 = [(1, 3, 4), (2, 3, 2), (3, 4, 3)]
    alt2 = [(1, 4, 10), (2, 4, 5), (3, 4, 3)]
    @test length(alt1) == n - 1 && length(alt2) == n - 1
    @test sum(w for (_, _, w) in alt1) == 9
    @test sum(w for (_, _, w) in alt2) == 18
    @test total < 9 < 18

    # MST の各辺はグラフに存在し、重みは正。
    edge_set = Set((min(u, v), max(u, v), w) for (u, v, w) in edges)
    for (u, v, w) in mst
        @test w > 0
        @test (min(u, v), max(u, v), w) in edge_set
    end

    println("Kruskal MST: edges 1-2(1), 2-3(2), 3-4(3) total=", total,
            "; n-1=3, connected, cut property holds; alternatives 9 and 18 are heavier.")
end
