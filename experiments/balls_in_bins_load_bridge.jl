# julia --startup-file=no experiments/balls_in_bins_load_bridge.jl
# 確率的負荷分散: balls-in-bins の最大負荷とランダム割り当ての不均衡 exact core。
# m 個のボールを n 個のビンへ独立一様に割り当て、全 n^m 割り当てを列挙して最大負荷の分布と
# 期待最大値を Rational で求める。誕生日/重複 (birthday_collision)・クーポン被覆
# (coupon_collector) と違い、ここは「どのビンが何個持つか」の最大値・負荷の偏りが主題。
#
# 負荷分散の原則: ランダム単一選択でも平均負荷 m/n だが最大負荷は偏る。完全均衡なら
# 最大=ceil(m/n)。各ボールが 2 個のランダム候補から空き/低負荷側を選ぶ power-of-two choices
# は最大負荷を劇的に下げる (単一選択 ~log n/log log n, 2 選択 ~log log n/log 2; 漸近は
# コメントのみで exact 検証しない)。GPU/レンダファーム・パイロット/MLMC サンプルの
# ノード/レベル/bin 割り当てと、稀に長いジョブ (M/G/1 PK, findings §3 の重い裾) の性能設計、
# Erlang/PK/Amdahl/Roofline と接続する。
using Test

# 全 n^m 割り当てを列挙し、最大負荷の度数分布 Dict(maxload => 回数) と総数を返す。
function max_load_counts(n, m)
    counts = Dict{Int,Int}()
    total = 0
    for choices in Iterators.product(ntuple(_ -> 1:n, m)...)
        loads = zeros(Int, n)
        for b in choices
            loads[b] += 1
        end
        mx = maximum(loads)
        counts[mx] = get(counts, mx, 0) + 1
        total += 1
    end
    return counts, total
end

expected_max(counts, total) = sum(k*v for (k, v) in counts) // total

@testset "Balls-in-bins: exact max-load distribution and imbalance" begin
    # n=2 bins, m=2 balls: 4 割り当て。(1,1),(2,1) は均衡 max1 (2通り),
    # (1,1),(2,2) は同一ビン max2 (2通り)。
    c2, t2 = max_load_counts(2, 2)
    @test t2 == 2^2 == 4
    @test c2[1] == 2 && c2[2] == 2
    @test expected_max(c2, t2) == 6//4 == 3//2
    @test c2[2]/t2 == 1//2                 # 全ボール同一ビン確率
    @test ceil(Int, 2/2) == 1              # 完全均衡の最大

    # n=3 bins, m=3 balls: 27 割り当て。
    # max=1: 全ビンに1個 (順列 3!=6)。max=3: 全ボール同一ビン (3)。残り 18 が max=2。
    c3, t3 = max_load_counts(3, 3)
    @test t3 == 3^3 == 27
    @test c3[1] == 6
    @test c3[2] == 18
    @test c3[3] == 3
    @test c3[1] + c3[2] + c3[3] == 27
    @test c3[1]//t3 == 2//9                # 均衡 (全ビン占有) 確率
    @test c3[3]//t3 == 1//9                # 全集中確率
    @test c3[2]//t3 == 2//3
    # 期待最大 = (1*6 + 2*18 + 3*3)/27 = 51/27 = 17/9。
    @test expected_max(c3, t3) == 17//9

    # 一般性: ランダム割り当ての期待最大は完全均衡 ceil(m/n) 以上 m 以下。
    for (n, m) in ((2,2), (3,3))
        c, t = max_load_counts(n, m)
        em = expected_max(c, t)
        @test em >= ceil(Int, m/n)
        @test em <= m
    end

    println("Balls-in-bins: 2/2 E[max]=3/2 (all-same 1/2); 3/3 max dist 1:6,2:18,3:3 -> E[max]=17/9;")
    println("  random single-choice imbalance > balanced ceil(m/n); power-of-two/least-loaded lowers tail max (asymptotic note only).")
end
