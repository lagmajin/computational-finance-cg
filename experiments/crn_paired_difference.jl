# julia --startup-file=no experiments/crn_paired_difference.jl
# 共通乱数 (CRN) ペア比較の差分散と、対偶平均との符号の違い。
# 同じ乱数で 2 アルゴリズム A,B を評価: Var(A)=Var(B)=v, Cov(A,B)=rho v。
# 差 D=A-B の平均の分散 = (2v/n)(1-rho)。独立ペア (rho=0) は 2v/n。
# 対偶「平均」が rho=-1 で得するのに対し、CRN「差」の比較は rho>0 で得し rho=+1 でゼロ。
using Test, Printf

diff_var_shared(v, rho, n) = 2*v*(1-rho)/n
diff_var_independent(v, n) = 2*v/n
avg_var_pair(v, rho) = v/2*(1+rho)     # (A+B)/2 の分散

@testset "CRN paired-difference variance vs antithetic average" begin
    v = 1
    n = 10
    # rho=1/2: 共有 CRN の差分散 1/n, 独立 2/n, 比 1-rho=1/2 (2 倍の効率)。
    @test diff_var_shared(v, 1//2, n) == 1//10
    @test diff_var_independent(v, n) == 1//5
    @test diff_var_shared(v, 1//2, n) / diff_var_independent(v, n) == 1//2
    @test diff_var_shared(v, 1//2, n) == (1-1//2) * diff_var_independent(v, n)

    # rho=0 で CRN の利得なし。rho<0 (負相関) では共有すると差分散はむしろ増える。
    @test diff_var_shared(v, 0, n) == diff_var_independent(v, n)
    @test diff_var_shared(v, -1//2, n) > diff_var_independent(v, n)
    # rho=+1 で差は決定的 (分散 0)。
    @test diff_var_shared(v, 1, n) == 0

    # 対偶平均は逆に rho=-1 でゼロ分散、rho=+1 で v (最悪)。
    @test avg_var_pair(v, -1) == 0
    @test avg_var_pair(v, 1) == v
    @test avg_var_pair(v, 1//2) == 3//4

    @printf("CRN difference: shared %.4f vs independent %.4f at rho=1/2 (ratio 1-rho=1/2); average wants rho=-1, difference wants rho=+1\n",
            Float64(diff_var_shared(v,1//2,n)), Float64(diff_var_independent(v,n)))
end
