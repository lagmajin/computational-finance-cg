# julia --startup-file=no experiments/dijkstra_shortest_path_bridge.jl
# グラフ/経路 OR: Dijkstra 最短経路 (非負重み) の exact core。
# minimum_spanning_tree_bridge.jl (全頂点を最小コストで繋ぐ MST/Kruskal) と違い、ここは
# 始点から各頂点への最小経路コストと先行頂点 (経路復元)、緩和条件を扱う。
# max_flow_min_cut (容量), birnbaum (冗長重要度), erlang (容量/待ち), gpu_pipeline/roofline
# (性能) と並ぶネットワーク/経路設計の基本。
#
# FE<->CG/パストレーシング対応: シーン/光源/経路グラフの最小コスト経路、レンダファーム/GPU
# ノード間ルーティング、ライトパス/経路サンプリングの「コストの安い経路・接続」のグラフ的
# 基礎。ただし実際の光輸送経路は決定論的最短経路ではなく確率的にサンプルされ、寄与は
# 重み・heavy-tail (rr_efficiency_multiseed, findings §3) を持つ。Dijkstra は決定論的重みの
# ルーティング/OR レンズで、トレーサのサンプリング分布や CI モデルではない。
using Test

# 単純 O(n^2) Dijkstra (n 小・非負 Int 重み)。両方向辺として登録。
function dijkstra(n, edges, src)
    adj = [Tuple{Int,Int}[] for _ in 1:n]
    for (u, v, w) in edges
        push!(adj[u], (v, w))
        push!(adj[v], (u, w))
    end
    INF = typemax(Int)
    d = fill(INF, n)
    prev = fill(0, n)
    used = falses(n)
    d[src] = 0
    for _ in 1:n
        u, best = 0, INF
        for i in 1:n
            if !used[i] && d[i] < best
                best, u = d[i], i
            end
        end
        u == 0 && break
        used[u] = true
        for (v, w) in adj[u]
            if d[u] + w < d[v]
                d[v] = d[u] + w
                prev[v] = u
            end
        end
    end
    return d, prev
end

function path_to(prev, target)
    path = Int[]
    cur = target
    while cur != 0
        pushfirst!(path, cur)
        cur = prev[cur]
    end
    return path
end

@testset "Dijkstra shortest path: distances, predecessor path, relaxation" begin
    # 5 頂点 7 辺 (非負)。始点 1 からの最短距離は 0,2,3,5,8。
    edges = [
        (1, 2, 2),
        (1, 3, 5),
        (2, 3, 1),
        (2, 4, 6),
        (3, 4, 2),
        (3, 5, 7),
        (4, 5, 3),
    ]
    n = 5
    d, prev = dijkstra(n, edges, 1)

    @test d == [0, 2, 3, 5, 8]
    @test d[1] == 0
    @test all(d .>= 0)

    # 最短経路復元: 1-2-3-4-5, コスト 2+1+2+3=8。
    path5 = path_to(prev, 5)
    @test path5 == [1, 2, 3, 4, 5]
    path_cost = sum(w for (u, v, w) in edges if
        (u, v) in zip(path5[1:end-1], path5[2:end]) ||
        (v, u) in zip(path5[1:end-1], path5[2:end]))
    @test path_cost == d[5] == 8

    # 緩和/最短性: 全辺 (u,v,w) で d[v] <= d[u]+w かつ d[u] <= d[v]+w。
    for (u, v, w) in edges
        @test d[v] <= d[u] + w
        @test d[u] <= d[v] + w
    end

    # 代替経路は 1->5 の最短 8 より高い: 1-3-5=5+7=12, 1-2-4-5=2+6+3=11。
    @test 5 + 7 == 12 > d[5]
    @test 2 + 6 + 3 == 11 > d[5]

    # 先行頂点は始点以外で 0 でなく、辺として存在する。
    edge_set = Set((min(u, v), max(u, v), w) for (u, v, w) in edges)
    for v in 2:n
        @test prev[v] != 0
        @test (min(prev[v], v), max(prev[v], v), d[v]-d[prev[v]]) in edge_set
    end

    println("Dijkstra: distances from 1 = ", string(d), "; path to 5 = 1-2-3-4-5 cost 8; relaxation holds on all edges.")
end
