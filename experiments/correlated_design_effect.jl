# julia --startup-file=no experiments/correlated_design_effect.jl
# 相関サンプル平均の design effect と有効試行数 (金融のバスケット/クラスタ相関)。
# N 個の交換可能な標本 X_i, 周辺分散 v, 共通ペア相関 rho (Cov=c=rho v)。
# Var(mean) = v/N * [1 + (N-1) rho], neff = N / [1 + (N-1) rho]。
using Test, Printf

mean_var(N, rho, v=1) = v/N * (1 + (N-1)*rho)
neff(N, rho) = N / (1 + (N-1)*rho)

@testset "Correlated-sample design effect and effective N" begin
    # 独立 rho=0: Var=v/N, neff=N。
    @test mean_var(8, 0) == 1//8
    @test neff(8, 0) == 8
    # 完全相関 rho=1: 平均しても分散 v, neff=1。
    @test mean_var(8, 1) == 1
    @test neff(8, 1) == 1
    # N=8, rho=1/4: Var = (1/8)(1+7/4) = 11/32, neff = 32/11。
    @test mean_var(8, 1//4) == 11//32
    @test neff(8, 1//4) == 32//11
    # 負の相関 (対偶): N=2, rho=-1 で平均分散 0 (完全反対称)。
    @test mean_var(2, -1) == 0
    # 分散は rho に関して単調増加 (負相関は平均を安定化)。
    @test mean_var(4, -1//4) < mean_var(4, 0) < mean_var(4, 1//4)
    # 対偶の効率 1/(1+rho): rho=-1 で無限大 (ゼロ分散)、rho=1 で 1/2。
    @test 1.0/(1.0 + (-1.0)) == Inf
    @test 1/(1 + 1) == 1//2

    @printf("N=8 rho=1/4: Var(mean)=%s neff=%s; rho=-1 N=2 antithetic zero var\n",
            string(mean_var(8, 1//4)), string(neff(8, 1//4)))
end
