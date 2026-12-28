# julia --startup-file=no experiments/median_voter_bridge.jl
# 社会選択/ロバスト集約: 中位投票者定理 (single-peaked preferences) と Condorcet 勝者 exact core。
# condorcet_jury.jl (独立二値の正解確率 p, 多数決の正解率) と違い、ここは順序付き政策空間で
# 各投票者が理想点からの距離で政策を順位づける空間的選好。単峰性・投票者数 odd・誠実投票では
# 中位理想点の政策が全政策対の多数決に勝つ唯一の Condorcet 勝者 (中位投票者定理)。
#
# 実験/MC のロバスト集約への橋渡し: パイロット/seed/レベル/履歴のノイジーな推定を中央値・
# アンサンブル・holdout でまとめる頑健集約は、heavy-tail 単発効率比 (findings §3/§6,
# rr_efficiency_multiseed の q=0.25 ロト/ゼロヒット) への実務的応答。median_of_means_robust,
# condorcet_jury/selection_bias_fdr (多数決・選抜), history_bias_holdout/guard,
# beta_binomial/gamma_poisson の信用/ヒット率と接続。ただし CRN/共有シーン/caustic/履歴重なり
# (camera_pair_roulette, history_overlap, total_covariance, findings §5 の C≈0 vs 共有ショック)
# のように推定が相関すると独立・誠実投票の Condorcet/多数決モデルはそのまま適用できない。
using Test

# v の理想点から見て政策 p が q より近い (strict 選好)。距離が等しければ indifferent (false)。
strict_pref(v, p, q) = abs(p - v) < abs(q - v)

# p が q に勝つ投票者数 (strict)。odd n で 2*votes>n が多数決勝利。
votes_for(p, q, ideals) = count(v -> strict_pref(v, p, q), ideals)
beats(p, q, ideals, n) = 2*votes_for(p, q, ideals) > n

function condorcet_winners(policies, ideals)
    n = length(ideals)
    [p for p in policies if all(q -> q == p || beats(p, q, ideals, n), policies)]
end

median_ideal(ideals) = sort(ideals)[length(ideals)÷2 + 1]

@testset "Median voter theorem: unique Condorcet winner = median ideal point" begin
    # プロファイル A: 3 投票者 理想 (1,3,5), 政策 grid 0..6, 中位 3。
    idealsA = (1, 3, 5)
    polA = collect(0:6)
    medA = median_ideal(idealsA)
    @test medA == 3

    # 中位 3 は全 q≠3 に strict 多数で勝つ。
    for q in polA
        q == 3 && continue
        @test beats(3, q, idealsA, 3)
    end
    # 中位政策 3 の Condorcet 勝者集合は {3} のみ (他政策は 3 に勝てない)。
    @test condorcet_winners(polA, idealsA) == [3]

    # 非中位の政策 1 は 3 に敗れる (v=1 のみ 1 支持, v=3,5 は 3)。
    @test votes_for(1, 3, idealsA) == 1
    @test !beats(1, 3, idealsA, 3)
    @test beats(3, 1, idealsA, 3)

    # プロファイル B: 3 投票者 理想 (0,2,4), 政策 grid 0..5, 中位 2。
    idealsB = (0, 2, 4)
    polB = collect(0:5)
    medB = median_ideal(idealsB)
    @test medB == 2
    for q in polB
        q == 2 && continue
        @test beats(2, q, idealsB, 3)
    end
    @test condorcet_winners(polB, idealsB) == [2]

    # 両プロファイルで中位理想点は政策 grid 上にあり、勝者は一意。
    @test medA in polA && medB in polB
    @test length(condorcet_winners(polA, idealsA)) == 1
    @test length(condorcet_winners(polB, idealsB)) == 1

    println("Median voter: ideals (1,3,5) -> unique Condorcet winner 3 over policies 0..6;")
    println("  ideals (0,2,4) -> winner 2 over 0..5; median beats every q by strict majority (single-peaked, odd n).")
end
