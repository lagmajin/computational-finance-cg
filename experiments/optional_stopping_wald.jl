# julia --startup-file=no experiments/optional_stopping_wald.jl
# Wald の恒等式 / optional stopping (有界停止時刻) の exact core。
# 逐次検定 SPRT (sprt_sequential_pilot.jl) と e-process (eprocess_anytime_pilot.jl)、
# ギャンブラーの破産の期待停止時間が依る martingale 停止定理を、ヒット数停止+キャップで
# 全列挙して E[S_tau] = p E[tau] を厳密 Rational 検算する。
# 注意: キャップ等の条件で tau が有界なら成立するが、無界 tau + 無制限倍増戦略では
# optional stopping は成立しない (doubling strategy の破産)。その非成立は本 core の外。
using Test, Printf

# X_i ∈ {0,1} Bernoulli(p=1/2)。k ヒットで早期停止、N 本でキャップ。
# 全 2^N 列を列挙し、停止時刻 tau とその時点の累積ヒット S_tau の期待値を Rational で。
function enumerate_stopped(k, N)
    etau = 0//1
    es = 0//1
    w = 1//(2^N)
    early_stopped = false
    for mask in 0:(2^N - 1)
        hits = 0
        tau = N
        stopped_hits = 0
        for i in 1:N
            x = (mask >> (N - i)) & 1
            hits += x
            if hits >= k
                tau = i
                stopped_hits = hits
                early_stopped = true
                break
            end
        end
        if tau == N
            stopped_hits = hits # キャップ到達時の累積
        end
        etau += w * tau
        es += w * stopped_hits
    end
    return (etau=etau, es=es, early=early_stopped)
end

@testset "Wald identity E[S_tau] = p E[tau] for capped hit stopping" begin
    p = 1//2
    # k=3 hits or cap N=6
    r = enumerate_stopped(3, 6)
    @test r.early == true
    @test r.etau <= 6
    @test r.etau > 0
    # Wald / optional stopping (S_n - n p は martingale, tau<=N 有界):
    @test r.es == p * r.etau
    # E[S_tau - p tau] = 0
    @test r.es - p * r.etau == 0

    # キャップが十分大きくても恒等式は成立 (早期停止が主)。
    r2 = enumerate_stopped(2, 8)
    @test r2.es == p * r2.etau
    @test r2.etau <= 8

    # k が大きくキャップ内に到達不能でも、キャップ停止なので恒等式は成立 (tau=N)。
    r3 = enumerate_stopped(100, 4)
    @test r3.early == false
    @test r3.etau == 4
    @test r3.es == p * r3.etau  # = E[total hits in 4] = 2

    # 構造: ヒット閾値 k を上げると平均停止は遅くなりうる (同 N で k=2 vs k=4)。
    a = enumerate_stopped(2, 8).etau
    b = enumerate_stopped(4, 8).etau
    @test a <= b

    @printf("Wald optional stopping: k=3,N=6 E[tau]=%s E[S_tau]=%s pE[tau]=%s (identity exact); unreachable k=100 -> tau=4, E[S]=%s\n",
            string(r.etau), string(r.es), string(p*r.etau), string(r3.es))
end
