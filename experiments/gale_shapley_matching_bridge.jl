# julia --startup-file=no experiments/gale_shapley_matching_bridge.jl
# 市場デザイン/OR 古典: Gale-Shapley 安定マッチング (受入保留 DA) exact core + GPU/タスク割当橋渡し。
#
# 提案側 prop_prefs[p] が受入側 w を順に提案し、受入側は今 held の提案者と比較して好む方を保持、
# 拒否された提案者は次の選好へ。全員がマッチするまで続く (deferred acceptance)。完全・厳密選好・
# 同数 n の 1対1 マッチングでは:
#   - 安定 (blocking pair なし): p が w を今の相手より好み、w も p を今の相手より好む (p,w) が存在しない。
#   - 提案側最適 (proposer-optimal): DA マッチングは全安定マッチングの中で各提案者に最良の相手を与える。
#   - 受入側最悲観 (acceptor-pessimal): 同時に各受入側には全安定マッチングの中で最悪の相手を与える。
#   - 提案側にとって strategy-proof (真実選好が最適; Roth)。
# shapley_value_attribution.jl の Shapley 値 (提携価値 v(S) を限界貢献で公正配分する移転効用・協力
# ゲーム) とは別概念。Gale-Shapley は序数的選好・非移転効用 (お金/価格なし) の安定マッチングで、
# 非協力 Nash/競争 (cournot, bertrand, nash_prisoners_dilemma) や Vickrey オークション (移転効用・
# 収益同等) とも異なる。Lloyd Shapley が Shapley 値と Gale-Shapley の両方に名を残すが別定理。
#
# CG/OR 橋渡し: GPU/並列ワーカーとレンダ/MLMC パイロット・タスク、経路ジョブとサーバ、タイルと
# デノイズ/エンコードワーカーの静的 1対1 割当のメカニズム古典。安定性=ワーカーとタスクの両方が
# 現在の割当から逸脱して組みたい blocking pair がない (暗黙の移住/再割当誘因がない) 状態、提案側最適は
# スケジューラ/ジョブ側の選好を優先する割当。max_flow_min_cut/erlang_b/erlang_c/mm1_queue/
# littles_law_throughput/gpu_pipeline/gpu_alloc/roofline_performance (容量・スループット・待ち行列)、
# auction_revenue_equivalence/vickrey (メカニズム/価格)、rr_optimal/neyman/pilot 配分 (計算予算)、
# camera_pair_roulette/history ペアリングと同じ資源割当・対応づけの OR 骨格を共有する。
# 注意: 静的・序数的・同数 1対1 の exact/toy。実レンダラの割当は容量・動的到着/待ち行列
# (erlang/mm1/little)・移転効用/コスト・異質/非厳密選好・故障・タスク依存性があり、GS の安定性は
# スループット/負荷均衡最適ではなく検証済み GPU スケジューラでもない。実スループット/タイミングは
# クラウド Linux/Julia ランナーと gpu ログ・実測が要る。Julia 1.13.5 フルパス --startup-file=no, stdlib のみ。
using Test, Printf

# 1..n の全順列 (n! 完全マッチング列挙; Combinatorics 不要)。
function allperms1(n)
    perms = Vector{Vector{Int}}()
    function gen(avail::Vector{Int}, cur::Vector{Int})
        if isempty(avail)
            push!(perms, copy(cur))
        else
            for idx in eachindex(avail)
                v = avail[idx]
                push!(cur, v)
                gen(vcat(avail[1:idx-1], avail[idx+1:end]), cur)
                pop!(cur)
            end
        end
    end
    gen(collect(1:n), Int[])
    return perms
end

# 提案側 prop_prefs[p] = 受入側 index の順位リスト、受入側 acc_prefs[w] = 提案者 index の順位リスト。
# 返す matching[p]=w (提案者→受入側), held[w]=p (受入側が保持する提案者)。
function gale_shapley(prop_prefs, acc_prefs)
    n = length(prop_prefs)
    acc_rank = [Dict(m => i for (i, m) in enumerate(pref)) for pref in acc_prefs]
    next_idx = ones(Int, n)
    held = fill(0, n)
    free = collect(1:n)
    while !isempty(free)
        p = popfirst!(free)
        w = prop_prefs[p][next_idx[p]]
        next_idx[p] += 1
        cur = held[w]
        if cur == 0
            held[w] = p
        elseif acc_rank[w][p] < acc_rank[w][cur]   # w は p を cur より好む
            held[w] = p
            push!(free, cur)                        # 置き換えられた cur は再び自由
        else
            push!(free, p)                          # 拒否された p は次の選好へ
        end
    end
    matching = zeros(Int, n)
    for w in 1:n
        matching[held[w]] = w
    end
    return matching, held
end

function is_stable(matching, prop_prefs, acc_prefs)
    n = length(matching)
    prop_rank = [Dict(a => i for (i, a) in enumerate(pref)) for pref in prop_prefs]
    acc_rank  = [Dict(m => i for (i, m) in enumerate(pref)) for pref in acc_prefs]
    inv = zeros(Int, n)                            # inv[w] = w とマッチした提案者
    for p in 1:n
        inv[matching[p]] = p
    end
    for p in 1:n, w in 1:n
        w == matching[p] && continue
        if prop_rank[p][w] < prop_rank[p][matching[p]]       # p は w を現相手より好む
            if acc_rank[w][p] < acc_rank[w][inv[w]]          # w も p を現相手より好む
                return false                                  # blocking pair
            end
        end
    end
    return true
end

@testset "Gale-Shapley: 2x2 concrete DA outcome and unique stability" begin
    # m1,m2 とも X(w1)>Y(w2); X は m2>m1, Y は m1 を好む。
    prop = [[1, 2], [1, 2]]
    acc  = [[2, 1], [1, 2]]
    matching, held = gale_shapley(prop, acc)

    # m1→X, m2→X 提案: X は m2 を保持し m1 を拒否、m1 は Y へ。(m1,Y),(m2,X)。
    @test held[1] == 2 && held[2] == 1
    @test matching == [2, 1]
    @test is_stable(matching, prop, acc)

    # もう一方の完全マッチング (m1,X),(m2,Y) は m2-X が blocking (m2 は X 好み, X は m2 好み)。
    @test !is_stable([1, 2], prop, acc)

    perms = allperms1(2)
    stable = [M for M in perms if is_stable(M, prop, acc)]
    @test stable == [[2, 1]]                  # DA 結果が唯一の安定マッチング
    @test length(perms) == 2
end

@testset "Gale-Shapley 3x3: DA is stable, proposer-optimal, acceptor-pessimal over all matchings" begin
    prop = [
        [1, 2, 3],   # A: X>Y>Z
        [1, 2, 3],   # B: X>Y>Z
        [2, 1, 3],   # C: Y>X>Z
    ]
    acc = [
        [2, 1, 3],   # X: B>A>C
        [1, 2, 3],   # Y: A>B>C
        [1, 2, 3],   # Z: A>B>C
    ]
    n = 3
    prop_rank = [Dict(a => i for (i, a) in enumerate(pref)) for pref in prop]
    acc_rank  = [Dict(m => i for (i, m) in enumerate(pref)) for pref in acc]

    matching, held = gale_shapley(prop, acc)

    # 完全マッチング (各受入側とちょうど 1 提案者) で DA は安定。
    @test sort(matching) == collect(1:n)
    @test all(1 <= matching[p] <= n for p in 1:n)
    @test is_stable(matching, prop, acc)

    perms = allperms1(n)
    @test length(perms) == factorial(n) == 6
    stable = [M for M in perms if is_stable(M, prop, acc)]
    @test length(stable) >= 1
    @test any(M -> M == matching, stable)

    # 提案側最適: 各提案者 p の DA 相手は、全安定マッチングで得られる最良 (rank 最小) の相手。
    for p in 1:n
        da_w = matching[p]
        da_rank = prop_rank[p][da_w]
        best_rank = minimum(prop_rank[p][M[p]] for M in stable)
        @test da_rank == best_rank
    end

    # 受入側最悲観: 各受入側 w の DA 保持者は、全安定マッチングで w が得る最悪 (rank 最大) の提案者。
    for w in 1:n
        da_m = held[w]
        da_rank = acc_rank[w][da_m]
        worst_rank = maximum(
            acc_rank[w][findfirst(==(w), M)] for M in stable)
        @test da_rank == worst_rank
    end

    @printf("Gale-Shapley DA 3x3: matching prop->acc = %s, held acc->prop = %s; stable=%d/%d, proposer-optimal & acceptor-pessimal verified by full enumeration\n",
            string(matching), string(held), length(stable), length(perms))
end
