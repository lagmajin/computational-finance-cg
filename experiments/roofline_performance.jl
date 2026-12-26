# julia --startup-file=no experiments/roofline_performance.jl
# Roofline 性能モデル exact core (計算屋根 vs メモリ帯域屋根)。
# 算術的強度 I [FLOP/byte], ピーク計算 C [FLOP/s], 帯域 B [byte/s]:
#   達成性能 P = min(C, B*I),   ridge point I* = C/B。
# I<I* はメモリ帯域律速 (P=B I), I>I* は計算律速 (P=C で頭打ち)。
# Amdahl (amdahl_speedup.jl) が並列化割合の speedup 上限なら、Roofline は
# 演算強度と帯域によるスループット天井。GPU/レンダラ (gpu_pipeline.jl, gpu_alloc.jl,
# gpu_tracer_ref.jl, history_time_budget.jl の実測 Roofline 見積り) の性能分析に対応。
using Test, Printf

roofline(C, B, I) = min(C, B*I)
ridge_point(C, B) = C / B
memory_bound(I, Istar) = I < Istar

@testset "Roofline: compute roof vs memory-bandwidth roof" begin
    # toy 単位: C=10 FLOP/s, B=2 byte/s -> ridge I*=5 FLOP/byte。
    C, B = 10, 2
    Istar = ridge_point(C, B)
    @test Istar == 5

    # メモリ律速域 (I<5): P=B I で I に線形。
    @test roofline(C, B, 1) == 2
    @test roofline(C, B, 4) == 8
    @test memory_bound(1, Istar)
    @test memory_bound(4, Istar)

    # ridge で両屋根が一致。
    @test roofline(C, B, 5) == 10
    @test B*Istar == C

    # 計算律速域 (I>5): P=C で頭打ち (帯域を増やしても伸びない)。
    @test roofline(C, B, 8) == 10
    @test roofline(C, B, 10) == 10
    @test !memory_bound(8, Istar)

    # 単調増加し ridge 後に平坦: 1,4,5,8,10 で 2,8,10,10,10。
    Is = [1, 4, 5, 8, 10]
    Ps = [roofline(C, B, I) for I in Is]
    @test Ps == [2, 8, 10, 10, 10]

    # 帯域 B を上げると ridge は下がりメモリ律速域が縮む; 計算 C を上げると ridge は上がる。
    @test ridge_point(C, 4) < Istar
    @test ridge_point(20, B) > Istar

    @printf("Roofline: C=%s B=%s ridge I*=%s; I=1 ->P=%s (mem), I=4 ->%s, I=5 ->%s, I=8 ->%s (compute cap); intensity up to ridge scales throughput, then flat\n",
            string(C), string(B), string(Istar),
            string(roofline(C,B,1)), string(roofline(C,B,4)),
            string(roofline(C,B,5)), string(roofline(C,B,8)))
end
