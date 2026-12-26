# julia --startup-file=no experiments/max_flow_min_cut.jl
# 最大流-最小カット定理 exact core (ネットワーク OR/グラフアルゴリズム)。
# 有向容量ネットワークで s-t 最大流の値は s を含み t を含まないカットの容量最小値に等しい。
# ここでは小さい固定 DAG の全 s-t カットを列挙して最小カットを求め、実行可能な最大フロー
# 割当 (容量制約・保存則) がその値を達成することで定理を exact Rational/Int 検算する。
# CPM クリティカルパス (critical_path_cpm.jl) が最長依存鎖なら、こちらは並列経路の
# 容量ボトルネックと合流・分流の OR/グラフ古典。gpu_pipeline/並列サービスのスループット上限にも対応。
using Test, Printf

# (u,v,cap) の辺集合。ノードは :s,:a,:b,:t。
const EDGES = [(:s,:a,3), (:s,:b,2), (:a,:t,2), (:b,:t,3)]
const NODES = [:s, :a, :b, :t]

function cut_capacity(S)
    cap = 0
    for (u,v,c) in EDGES
        if (u in S) && !(v in S)
            cap += c
        end
    end
    return cap
end

# 中央ノード middle の部分集合 (s は S 固定, t は T 固定) を bitmask で列挙。
function all_cut_capacities(middle)
    caps = Int[]
    m = length(middle)
    for mask in 0:(2^m - 1)
        S = Set{Any}([:s])
        for (i,node) in enumerate(middle)
            if (mask >> (i-1)) & 1 == 1
                push!(S, node)
            end
        end
        push!(caps, cut_capacity(S))
    end
    return caps
end

@testset "Max-flow min-cut: feasible flow value equals minimum cut" begin
    middle = [:a, :b]
    caps = all_cut_capacities(middle)
    # 4 カット: {s}=5, {s,a}=4, {s,b}=6, {s,a,b}=5。
    @test caps == [5, 4, 6, 5]
    mincut = minimum(caps)
    @test mincut == 4

    # 実行可能フロー: a 経路 2, b 経路 2 (s 流出=4, t 流入=4)。
    flow = Dict((:s,:a)=>2, (:a,:t)=>2, (:s,:b)=>2, (:b,:t)=>2)
    # 容量制約 0<=f<=cap。
    for (u,v,c) in EDGES
        f = get(flow, (u,v), 0)
        @test 0 <= f <= c
    end
    # 保存則 (内部 a,b): 流入=流出。
    @test flow[(:s,:a)] == flow[(:a,:t)]   # a: 2=2
    @test flow[(:s,:b)] == flow[(:b,:t)]   # b: 2=2
    # 総量: s 流出 = t 流入 = 4。
    out_s = flow[(:s,:a)] + flow[(:s,:b)]
    in_t  = flow[(:a,:t)] + flow[(:b,:t)]
    @test out_s == in_t == 4

    # 最大流=最小カット (この割当が達成)。
    @test out_s == mincut

    # 個別ボトルネック: a 経路は min(s->a=3, a->t=2)=2, b 経路は min(2,3)=2。
    @test min(3,2) + min(2,3) == 4

    @printf("Max-flow/min-cut: cuts {s}=5,{s,a}=4,{s,b}=6,{s,a,b}=5; min cut=%s; feasible flow a-path=2,b-path=2 value=%s (max-flow=min-cut)\n",
            string(mincut), string(out_s))
end
