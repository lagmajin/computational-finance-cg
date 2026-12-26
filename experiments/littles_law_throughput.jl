# julia --startup-file=no experiments/littles_law_throughput.jl
# Little の法則 L = λ W の exact core（待ち行列/スループット/在庫の OR 古典）。
# 安定した待ち行列・パイプラインで、平均 WIP L はスループット λ と平均通過時間 W の積。
# 離散事象シミュレーション・レンダリング/パイロット処理パイプライン (gpu_pipeline.jl,
# pilot_cost.jl, history_time_budget.jl) の「並行ジョブ数・処理率・レイテンシ」の関係を
# サンプリング/予算スループットへ接続する。Amdahl (amdahl_speedup.jl) が並列 speedup 上限、
# Little は flow の平均在庫と待ち時間の関係を与える。
using Test, Printf

# L: 平均システム内ジョブ数 (WIP), λ: 平均到着/処理率 (jobs/時間), W: 平均通過時間。
littles_law(λ, W) = λ * W
throughput_from_wip(L, W) = L / W
flowtime_from_wip(L, λ) = L / λ

@testset "Little's law: WIP = throughput * flow time" begin
    # 基本 exact 例: λ=3 jobs/時間, W=2 時間 -> L=6 WIP。
    @test littles_law(3//1, 2//1) == 6
    @test throughput_from_wip(6, 2) == 3
    @test flowtime_from_wip(6, 3) == 2

    # 分数・低レート例も Rational で。
    @test littles_law(1//2, 4//1) == 2          # 0.5 job/時間 * 4 時間 = 2
    @test littles_law(5//2, 2//5) == 1          # 2.5 * 0.4 = 1
    @test flowtime_from_wip(2, 1//2) == 4

    # 単位の一貫: L/W=λ, L/λ=W の逆関係。
    for (λ, W) in ((3//1, 2//1), (1//2, 4//1), (5//2, 2//5))
        L = littles_law(λ, W)
        @test throughput_from_wip(L, W) == λ
        @test flowtime_from_wip(L, λ) == W
    end

    # 傾向: 固定 λ で W 増 -> WIP 増、固定 W で λ 増 -> WIP 増。
    @test littles_law(2, 3) < littles_law(2, 5)
    @test littles_law(2, 4) < littles_law(4, 4)

    # パイロット/レンダラ解釈: 処理率 λ=100 samples/時間、平均レイテンシ W=1/100 時間なら
    # 平均並行ジョブ L=1 (スループットとレイテンシが釣り合う)。
    λs, Ws = 100, 1//100
    @test littles_law(λs, Ws) == 1

    @printf("Little's law: lambda=%s W=%s -> L=%s WIP; inverse L/W=lambda, L/lambda=W; pipeline 100/hr * 1/100 hr = %s concurrent\n",
            "3", "2", string(littles_law(3//1,2//1)), string(littles_law(λs, Ws)))
end
