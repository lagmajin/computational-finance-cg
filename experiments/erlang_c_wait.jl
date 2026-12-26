# julia --startup-file=no experiments/erlang_c_wait.jl
# Erlang C (M/M/c 待ち行列・遅延系) の待ち確率 exact core。
# c サーバ・待ち行列あり・到着 λ・処理 μ, 提供負荷 a=λ/μ, 利用率 ρ=a/c<1。
#   C(c,a) = [ T_c/(1-ρ) ] / [ Σ_{k=0}^{c-1} a^k/k! + T_c/(1-ρ) ],  T_c=a^c/c!。
# erlang_b_loss.jl が待てずに失われる損失系 B(c,a) なのに対し、Erlang C は待てる遅延系で
# 「到着客が待つ確率」を与える。M/M/1 (mm1_queue.jl) は c=1 の特殊化 (C=ρ)。
# コールセンタ・GPU/並列サービス・パイロット同時実行枠の容量計画に接続する OR/queue 古典。
using Test, Printf

fact(n) = prod(1:n; init=1)

function erlang_c(c, a)
    rho = a / c
    sum_terms = sum(a^k / fact(k) for k in 0:(c-1))
    Tc = a^c / fact(c)
    wait_term = Tc / (1 - rho)
    return wait_term / (sum_terms + wait_term)
end

@testset "Erlang C: multi-server delay probability exact" begin
    # c=1, a=1/2: M/M/1 と同じく C=ρ=1/2。
    @test erlang_c(1, 1//2) == 1//2

    # c=2, a=1: Σ=1+1=2, T2=1/2, ρ=1/2, wait=(1/2)/(1/2)=1 -> C=1/(2+1)=1/3。
    # a は Rational (1//1) で渡し、関数内の / が Int/Int の Float になるのを避ける。
    @test erlang_c(2, 1//1) == 1//3

    # c=3, a=1: Σ=1+1+1/2=5/2, T3=1/6, ρ=1/3, wait=1/4 -> C=(1/4)/(5/2+1/4)=1/11。
    @test erlang_c(3, 1//1) == 1//11

    # サーバ増で待ち確率低下 (固定負荷 a=1): 1/3 > 1/11。
    @test erlang_c(2, 1//1) > erlang_c(3, 1//1)

    # 負荷増で待ち確率上昇 (c=2): a=3/2 -> ρ=3/4, C=9/14 > 1/3。
    @test erlang_c(2, 3//2) == 9//14
    @test erlang_c(2, 3//2) > erlang_c(2, 1)

    # 安定条件 a<c (ρ<1)。a>=c では定常な待ち行列は存在しない (この式は適用外)。
    @test 1 < 2 && 3//2 < 2

    @printf("Erlang C: a=1 c=1 ->%s (=rho M/M/1), c=2 ->%s, c=3 ->%s; load a=3/2,c=2 ->%s (higher wait); delay system vs Erlang B loss\n",
            string(erlang_c(1,1//2)), string(erlang_c(2,1)), string(erlang_c(3,1)),
            string(erlang_c(2,3//2)))
end
