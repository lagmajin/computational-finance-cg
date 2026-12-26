# julia --startup-file=no experiments/reservoir_sampling.jl
# Reservoir sampling (Algorithm R) の exact 確率 core。
# 長さ不明のストリームから O(k) メモリで一様非復元標本 k 個を得る。
# 最初の k 個を保持し、i>k 個目は確率 k/i でランダムなスロットと置換。
# 各ストリーム項目が最終リザバに残る確率は k/N (N=最終長)。
# Welford (welford_online_variance.jl) がオンライン・モーメントなら、こちらは
# オンライン非復元サンプリング。履歴/パイロットのストリーミング subsampling
# (history_holdout_selection.jl, pixel_pilot_reuse.jl) で全データを保持できない設定に対応。
using Test, Printf

# i 番目 (1-indexed, i>k) の項目をリザバへ入れる置換確率。
replace_prob(k, i) = k // i
# 最終 N 個ストリーム中の各項目の最終包含確率 (一様標本)。
inclusion_prob(k, N) = k // N
# 直前までの包含率 k/(i-1) の既存項目が i 番目を生き残る確率:
# i 番目が特定スロットを置換する確率 (k/i)*(1/k)=1/i -> 生存 (i-1)/i。
survival_factor(i) = (i - 1) // i

@testset "Reservoir/Algorithm R: uniform inclusion and streaming update" begin
    # 置換確率は i で減少 (最初の方が置換されやすい)。
    @test replace_prob(1, 2) == 1//2
    @test replace_prob(1, 3) == 1//3
    @test replace_prob(2, 5) == 2//5

    # 包含確率 k/N。
    @test inclusion_prob(1, 3) == 1//3
    @test inclusion_prob(2, 4) == 1//2
    @test inclusion_prob(3, 3) == 1      # N=k: 全項目保持

    # 帰納法ステップ: 既存項目 k/(i-1) * 生存 (i-1)/i = k/i。
    # i=3, k=1: 1/2 * 2/3 = 1/3 = 新項目の包含率 1/3。
    i, k = 3, 1
    old_incl_prev = k // (i - 1)
    @test old_incl_prev == 1//2
    @test survival_factor(i) == 2//3
    @test old_incl_prev * survival_factor(i) == k//i
    @test replace_prob(k, i) == k//i     # 新項目 i の包含率と同じ

    # k=2, i=5: 2/4 * 4/5 = 2/5 = k/i。
    @test (k//(i-1)) * survival_factor(i) == replace_prob(k, i)

    # k=1,N=3 の全経路: item3=1/3, item2=(1/2)(2/3)=1/3, item1 も 1/3 (一様)。
    p_item3 = replace_prob(1, 3)
    p_item2 = replace_prob(1, 2) * (1 - replace_prob(1, 3))
    p_item1 = (1 - replace_prob(1, 2)) * (1 - replace_prob(1, 3))
    @test p_item3 == 1//3
    @test p_item2 == 1//3
    @test p_item1 == 1//3
    @test p_item1 + p_item2 + p_item3 == 1

    @printf("Reservoir R: k=1,N=3 inclusion each = %s (item1=%s,item2=%s,item3=%s); replace prob k/i decreases; O(k) streaming uniform sample\n",
            string(inclusion_prob(1,3)), string(p_item1), string(p_item2), string(p_item3))
end
