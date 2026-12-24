# julia --startup-file=no experiments/regime_switching_markov.jl
# 金融のレジームスイッチング (Hamilton 型) の 2 状態対称マルコフ連鎖。
# 遮蔽/可視性の切替 (研究ノート: 切替確率 0.1, 2000 フレーム) と HMM フィルタ
# (hmm_switching_filter.jl)・固定 EWMA beta=0.9 のメモリを閉形式で接続する。
using Test, Printf

# 対称遷移行列 A = [[1-p, p],[p, 1-p]] (行: 現状態, 列: 次状態)。
transition(p) = [1-p p; p 1-p]

@testset "Regime-switching Markov chain: stationary, dwell, mixing" begin
    p = 1//10
    A = transition(p)
    @test A == [9//10 1//10; 1//10 9//10]
    @test all(isapprox.(sum(A, dims=2), 1))

    # 定常分布 pi A = pi は対称性から (1/2, 1/2)。
    pi = [1//2, 1//2]
    @test pi' * A == pi'
    @test pi[1] == pi[2]

    # 固有値 1 と 1-2p = 4/5。|lambda2|^n が混合 (状態間の記憶の減衰)。
    lambda2 = 1 - 2*p
    @test lambda2 == 4//5
    @test 0 < lambda2 < 1

    # 状態の平均滞留時間 (幾何, 切替確率 p/step) = 1/p = 10 フレーム。
    dwell = 1/p
    @test dwell == 10

    # 固定 EWMA e = beta e_prev + (1-beta) K の実効メモリ 1/(1-beta)。
    # beta=0.9 は 10 フレームで、平均滞留時間と同じ時間スケール。
    beta = 9//10
    @test 1/(1-beta) == dwell

    # p=0 (切替なし) で lambda2=1, 滞留無限; p=1/2 で lambda2=0, 1 ステップ混合。
    @test 1 - 2*(0//1) == 1
    @test 1 - 2*(1//2) == 0

    @printf("p=%s: stationary (1/2,1/2), lambda2=%s, dwell=%d frames, EWMA 0.9 memory=%d\n",
            string(p), string(lambda2), dwell, 1/(1-beta))
end
