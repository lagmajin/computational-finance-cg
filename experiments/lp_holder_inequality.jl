# julia --startup-file=no experiments/lp_holder_inequality.jl
# Hölder / Lp ノルム不等式 (p=1,q=∞ と三角不等式) の exact core。
# Cauchy-Schwarz (cauchy_schwarz_covariance.jl) は p=q=2 の特殊ケース。一般 Hölder:
#   sum |x_i y_i| <= ||x||_p ||y||_q,  1/p+1/q=1。
# ここでは平方根を避けて厳密 Rational で検算できる p=1, q=∞ と L1/L∞ ノルム・
# 三角不等式を扱う。IS 重み・ESS/Kish・リスク bound の Lp 評価の基礎不等式。
using Test, Printf

norm1(x) = sum(abs, x)
norminf(x) = maximum(abs, x)
dot_abs(x, y) = sum(abs(x[i]*y[i]) for i in eachindex(x))

@testset "Hölder p=1/q=inf, norm monotonicity and triangle inequality" begin
    x = [1, -2, 3]
    y_const = [2, 2, 2]      # |y| 一定 -> p=1/∞ Hölder で等号
    y_var = [1, -3, 2]

    # L1/L∞ ノルム。
    @test norm1(x) == 6
    @test norminf(x) == 3
    @test norm1(y_const) == 6
    @test norminf(y_const) == 2

    # Hölder p=1, q=∞: Σ|xi yi| <= ||x||_1 max|y|。
    @test dot_abs(x, y_const) == 12
    @test norm1(x)*norminf(y_const) == 12
    @test dot_abs(x, y_const) <= norm1(x)*norminf(y_const)   # 等号 (|y| 一定・同符号)
    @test dot_abs(x, y_var) <= norm1(x)*norminf(y_var)       # 一般は strict 以下
    @test norminf(y_var) == 3

    # ノルム単調性 (計数測度): ||x||_1 >= ||x||_∞。
    @test norm1(x) >= norminf(x)
    @test norm1([1,1]) == 2 >= 1

    # 三角不等式: L1 と L∞ で ||x+y|| <= ||x||+||y||。
    z = [1, -1, 0]
    w = [0, 1, 1]
    @test norm1(z .+ w) <= norm1(z) + norm1(w)
    @test norminf(z .+ w) <= norminf(z) + norminf(w)
    @test norm1(z .+ w) == norm1([1,0,1]) == 2

    # CS (p=q=2) は Hölder の特殊ケース: |Σxy| <= sqrt(Σx²)sqrt(Σy²)。
    # ここでは p=1/∞ の exact 版がその Lp 一般化の一端であることを note で接続。

    @printf("Holder L1/Linf: x=%s ||x||1=%s ||x||inf=%s; dot|x*y_const|=%s = ||x||1 max|y|=%s (equality); variable y also bounded\n",
            string(x), string(norm1(x)), string(norminf(x)),
            string(dot_abs(x,y_const)), string(norm1(x)*norminf(y_const)))
end
