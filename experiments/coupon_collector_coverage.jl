# julia --startup-file=no experiments/coupon_collector_coverage.jl
# Coupon collector 問題の期待サンプル数 n H_n の exact core。
# n 種類を一様 iid に集めるとき、i 種類収集済みなら次の新規までの期待待ちは n/(n-i)。
# 合計 E[T_n]=sum_{i=0}^{n-1} n/(n-i)=n H_n, H_n=sum_{k=1}^n 1/k。
# パイロットで全 MLMC レベル/光源/状態を被覆するのに必要なサンプル数、重なり・衝突
# (camera_pair_roulette.jl, history_overlap.jl, difference_overlap.jl) と被覆率
# (hill_coverage.jl, subsampling_ci.jl) の古典的な期待値ベースラインを与える。
using Test, Printf

harmonic(n) = sum(1//k for k in 1:n)
coupon_expected(n) = n * harmonic(n)
stage_wait(n, i_collected) = n // (n - i_collected)

@testset "Coupon collector: expected samples to full coverage" begin
    # 調和数 H_n と n H_n の厳密値。
    @test harmonic(1) == 1
    @test harmonic(2) == 3//2
    @test harmonic(3) == 11//6
    @test harmonic(4) == 25//12

    @test coupon_expected(1) == 1
    @test coupon_expected(2) == 3
    @test coupon_expected(3) == 11//2
    @test coupon_expected(4) == 25//3

    # 段階別待ち時間の和 = n H_n (幾何待ちの更新和)。
    for n in (2, 3, 4)
        stage_sum = sum(stage_wait(n, i) for i in 0:(n-1))
        @test stage_sum == coupon_expected(n)
    end
    # n=2: 最初の新規は必ず 1、2種目目は期待 2 -> 合計 3。
    @test stage_wait(2, 0) == 1
    @test stage_wait(2, 1) == 2

    # 種類が増えると必要期待サンプルは単調増加 (n H_n)。
    @test coupon_expected(4) > coupon_expected(3) > coupon_expected(2) > coupon_expected(1)

    # 被覆の文脈: 全 n レベル/光源を一度は引くには ~n log n のオーダーが必要で、
    # 固定 n パイロットでは未被覆 (ゼロヒット) が残りうる (tail_floor/inverse_binomial と接続)。

    @printf("Coupon collector: E[T_n]=n H_n; n=2 -> %s, n=3 -> %s, n=4 -> %s (H4=%s); stages sum matches\n",
            string(coupon_expected(2)), string(coupon_expected(3)),
            string(coupon_expected(4)), string(harmonic(4)))
end
