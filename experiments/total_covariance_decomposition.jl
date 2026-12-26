# julia --startup-file=no experiments/total_covariance_decomposition.jl
# 共分散の全分解 (law of total covariance) の exact core。
#   Cov(X,Y) = E[ Cov(X,Y|Z) ] + Cov( E[X|Z], E[Y|Z] )
# rao_blackwell_total_variance.jl が1変数の Var 分解 (Var X = Var(E[X|Y])+E[Var(X|Y)])
# なのに対し、こちらは2変数の共分散分解。制御変量 (control_variate_linear.jl)・
# CRN/hedge ratio (crn_paired_difference.jl, hedge_ratio_basis_risk.jl)・
# Rao-Blackwell/条件付き MC の最適 beta=Cov/Var が依る共分散を、群内と群間に分ける。
using Test, Printf

@testset "Law of total covariance: within-group plus between-group means" begin
    # Z∈{0,1} 各 1/2。各 Z 内は等確率2点。全体の4 outcome は各 1/4。
    # Z=0: (X,Y)=(0,0),(2,2)  -> 平均 (1,1), 群内 Cov=+1
    # Z=1: (X,Y)=(2,2),(4,4)  -> 平均 (3,3), 群内 Cov=+1
    data = [(0,0,0), (0,2,2), (1,2,2), (1,4,4)]   # (z,x,y), 各全体確率 1/4
    w = 1//4

    # 全体モーメント。Y=X なので Cov(X,Y)=Var(X)=2。
    EX  = sum(w*x for (z,x,y) in data)
    EY  = sum(w*y for (z,x,y) in data)
    EXY = sum(w*x*y for (z,x,y) in data)
    @test EX == 2
    @test EY == 2
    @test EXY == 6
    total_cov = EXY - EX*EY
    @test total_cov == 2

    # 群内: 条件付き平均と共分散 (群内確率 1/2)。
    gw = 1//2
    g0 = [(0,0),(2,2)]; g1 = [(2,2),(4,4)]
    mean_g(g) = (sum(gw*x for (x,y) in g), sum(gw*y for (x,y) in g))
    cov_g(g) = begin
        mx, my = mean_g(g)
        sum(gw*(x-mx)*(y-my) for (x,y) in g)
    end
    mx0, my0 = mean_g(g0); mx1, my1 = mean_g(g1)
    @test (mx0, my0) == (1, 1)
    @test (mx1, my1) == (3, 3)
    c0, c1 = cov_g(g0), cov_g(g1)
    @test c0 == 1
    @test c1 == 1
    E_within = gw*c0 + gw*c1
    @test E_within == 1

    # 群間: 条件付き平均 (1,1),(3,3) の Z 上での共分散。
    E_mx = gw*mx0 + gw*mx1
    E_my = gw*my0 + gw*my1
    between = gw*(mx0-E_mx)*(my0-E_my) + gw*(mx1-E_mx)*(my1-E_my)
    @test E_mx == 2
    @test E_my == 2
    @test between == 1

    # 恒等式: total = E[within Cov] + Cov(between means)。
    @test total_cov == E_within + between
    @test E_within == 1
    @test between == 1

    # 解釈: 制御変量/CRN の共分散には「条件(光源・履歴・群)内の共変動」と
    # 「条件平均が群間で共に動く」成分の2種があり、条件付き MC/RB は前者を平均しても
    # 後者 (共通ショック w の事後平均, paired_history_rb.jl) は残りうる。

    @printf("Total covariance: Cov(X,Y)=%s = E[Cov|Z]=%s within + Cov(E[X|Z],E[Y|Z])=%s between; Y=X, Var X=2 split 1+1\n",
            string(total_cov), string(E_within), string(between))
end
