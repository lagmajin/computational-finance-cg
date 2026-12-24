# julia --startup-file=no experiments/gamblers_ruin_barrier.jl
# ギャンブラーの破産: 対称 ±1 ランダムウォークの有限バリア到達確率と吸収時間。
# 金融のバリアオプション・早期行使・RR 停止深さの離散的な厳密コア
# (連続ブラウン橋のバリア実験 sobol_barrier/linear_boundary の離散版)。
using Test, Printf

# 対称フェアゲーム, 開始 0, 上側 +a, 下側 -b。
hit_upper_prob(a, b) = b / (a + b)          # P(+a before -b)
expected_duration(a, b) = a * b             # 吸収までの期待ステップ数

@testset "Gambler's ruin finite barrier (fair random walk)" begin
    # a=2, b=3: 上側 +2 が先に当たる確率 3/5, 期待時間 6。
    @test hit_upper_prob(2, 3) == 3//5
    @test expected_duration(2, 3) == 6
    # 非対称 a=3, b=1: 近い下側 -1 が先に当たりやすく P(+3)=1/4, 時間 3。
    @test hit_upper_prob(3, 1) == 1//4
    @test expected_duration(3, 1) == 3
    # 対称バリア a=b=N: どちらかに当たる確率 1/2, 期待時間 N^2。
    for N in (1, 2, 5, 10)
        @test hit_upper_prob(N, N) == 1//2
        @test expected_duration(N, N) == N^2
    end
    # 開始 0 で上側が遠いほど (+a が大きいほど) 上側到達確率は下がる。
    @test hit_upper_prob(5, 1) < hit_upper_prob(1, 5)

    @printf("a=2,b=3: P(hit +a first)=%s, E[steps]=%d\n",
            string(hit_upper_prob(2, 3)), expected_duration(2, 3))
end
