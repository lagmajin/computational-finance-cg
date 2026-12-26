# julia --startup-file=no experiments/qmc_discrepancy_koksma.jl
# 1D star discrepancy と Koksma-Hlawka 不等式の exact core。
# QMC/低 discrepancy 列 (Sobol: sobol_bridge.jl, mlqmc_bridge_core.jl; レンダリングの
# 多次元積分) の誤差は MC の確率的 O(1/sqrt N) ではなく決定論的に V(f) D_N^* で抑えられ、
# 低 discrepancy 列では ~(log N)^d/N。ここでは 1D ソート点の D_N^* を厳密 Rational で計算し、
# 等間隔 midpoint 則が D=1/(2N) の最適クラスであること、クラスタ点が悪いこと、
# 積分誤差が V(f)D 以下になること (Koksma-Hlawka 1D) を検証する。
using Test, Printf

# ソート済み Rational 点 xs in (0,1) の star discrepancy:
# D_N^* = max( max_i (i/N - x_i), max_i (x_i - (i-1)/N) )。
function star_discrepancy(xs)
    N = length(xs)
    t1 = maximum(i//N - xs[i] for i in 1:N)
    t2 = maximum(xs[i] - (i-1)//N for i in 1:N)
    return max(t1, t2)
end

midpoint_grid(N) = [(2i-1)//(2N) for i in 1:N]

@testset "1D star discrepancy, midpoint optimality, Koksma-Hlawka bound" begin
    # midpoint/stratified grid x_i=(2i-1)/(2N): 各 i で両項 = 1/(2N) -> D=1/(2N)。
    for (N, expected) in ((1, 1//2), (2, 1//4), (4, 1//8), (8, 1//16))
        xs = midpoint_grid(N)
        @test star_discrepancy(xs) == expected
    end

    # クラスタした2点 {0.1,0.2}: [0.2,1] が未被覆で D=4/5 (midpoint N=2 の 1/4 より悪い)。
    clustered = [1//10, 2//10]
    Dc = star_discrepancy(clustered)
    @test Dc == 4//5
    @test Dc > star_discrepancy(midpoint_grid(2))

    # Koksma-Hlawka 1D: |mean f - integral f| <= V(f) D_N^*。
    # f(x)=x は V=1, integral=1/2。
    integral_x = 1//2
    # midpoint 則は対称なので平均=積分 (誤差 0)、bound 1/(2N)。
    for N in (2, 4)
        xs = midpoint_grid(N)
        est = sum(xs) / N
        err = abs(est - integral_x)
        D = star_discrepancy(xs)
        @test err == 0
        @test err <= D
    end
    # クラスタ点: 平均=(0.1+0.2)/2=3/20, 誤差=1/2-3/20=7/20 <= V*D=4/5。
    est_c = sum(clustered) / 2
    err_c = abs(integral_x - est_c)
    @test est_c == 3//20
    @test err_c == 7//20
    @test err_c <= Dc                       # 7/20 <= 4/5
    @test err_c < 1                         # V(f)=1

    # N を増やすと midpoint discrepancy は 1/N で減少 (QMC の決定論的収束の 1D 模型)。
    @test star_discrepancy(midpoint_grid(8)) < star_discrepancy(midpoint_grid(2))

    @printf("QMC discrepancy: midpoint N=1,2,4,8 D=1/(2N) (1/2,1/4,1/8,1/16); clustered {.1,.2} D=%s, f=x quadrature err=%s <= V*D=%s; midpoint err=0\n",
            string(Dc), string(err_c), string(Dc))
end
