# julia --startup-file=no experiments/amdahl_speedup.jl
# Amdahl の法則 (並列化 speedup の上限) の exact core。
# 並列化可能割合 p、直列割合 1-p、N ワーカ:
#   S(N) = 1 / ((1-p) + p/N),   N→∞ で S_max = 1/(1-p)。
# GPU/マルチコア・レンダラ (gpu_pipeline.jl, gpu_alloc.jl, gpu_tracer_ref.jl) の
# スケジューリング/I-O/スカラー traversal の直列部が並列 speedup に天井を作る。
# history_time_budget.jl は実測の更新/パス時間比から Amdahl 上限の実現度を出す実験で、
# ここはその理論法則を厳密 Rational で固定する exact core。
using Test, Printf

amdahl_speedup(p, N) = 1 / ((1 - p) + p/N)
amdahl_limit(p) = 1 / (1 - p)

@testset "Amdahl's law: serial fraction caps parallel speedup" begin
    # p=4/5 (80% 並列), 直列 1/5。
    p = 4//5
    @test amdahl_limit(p) == 5

    # N=1: speedup 1。
    @test amdahl_speedup(p, 1) == 1
    # N=2: 1/(1/5 + (4/5)/2)=1/(1/5+2/5)=5/3。
    @test amdahl_speedup(p, 2) == 5//3
    # N=4: 1/(1/5+1/5)=5/2。
    @test amdahl_speedup(p, 4) == 5//2

    # 有限 N は上限未満で単調増加 (収穫逓減)。
    S1, S2, S4, S8 = (amdahl_speedup(p, N) for N in (1,2,4,8))
    @test S1 < S2 < S4 < S8
    @test S8 == 10//3
    @test S8 < amdahl_limit(p)

    # 完全直列 p=0: どの N でも speedup 1、上限 1。
    @test amdahl_speedup(0, 8) == 1
    @test amdahl_limit(0) == 1

    # 完全並列 p=1: speedup=N、上限は無限 (直列部ゼロ)。
    @test amdahl_speedup(1, 3) == 3
    @test amdahl_speedup(1, 8) == 8

    # 直列割合が大きいほど上限は低い: p=1/2 -> 2, p=4/5 -> 5, p=9/10 -> 10。
    @test amdahl_limit(1//2) == 2
    @test amdahl_limit(4//5) == 5
    @test amdahl_limit(9//10) == 10

    @printf("Amdahl: p=4/5 serial=1/5 S(1)=%s S(2)=%s S(4)=%s S(8)=%s limit=%s; p=0 ->1, p=1 ->N\n",
            string(S1), string(S2), string(S4), string(S8), string(amdahl_limit(p)))
end
