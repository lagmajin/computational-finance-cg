# julia --startup-file=no experiments/quadrature_exactness_bridge.jl
# FE->CG 橋渡し (数値積分): Newton-Cotes 台形則・中点則・Simpson 則の多項式精度と誤差を exact Rational で。
#
# レンダリング方程式/ピクセル輝度・面光源・半球の積分は、可視性・不連続のため MC が主役だが、
# 滑らかな低次元因子 (解析光源・SH・1D/2D radiance・form factor) には決定論的 quadrature が有効。
# 台形則は 1 次以下で exact・滑らかな関数で O(h^2)、Simpson 則は 3 次以下で exact・O(h^4)。
# MC の O(N^-1/2)・QMC の O(log^d N/N) (qmc_discrepancy_koksma, sobol_bridge, mlqmc) と対比される
# 決定論的積分誤差。FE の数値積分/誤差評価・Richardson 補外とも接続。
# 注意: simpsons_paradox.jl は統計のシンプソンのパラドックス (交絡) で、ここの Simpson 積分則とは別。
# レンダリング被積分関数は可視性で滑らかさを失い、高次 quadrature より MC/ray sampling が有利な点に注意。
using Test, Printf

# テスト用単項式 (Rational 入力で Rational を返す)。
f0(x) = 1
f1(x) = x
f2(x) = x*x
f3(x) = x*x*x
f4(x) = x*x*x*x

# [0,1] を n 等分した合成台形則 (節点 i/n)。
function trapezoid(f, n)
    h = 1//n
    s = (f(0//1) + f(1//1)) * (1//2)
    for i in 1:(n-1)
        s += f(i//n)
    end
    return h*s
end

# 単一 Simpson パネル [0,1] (中点 1/2)。
simpson(f) = (f(0//1) + 4*f(1//2) + f(1//1)) * (1//6)

# 中点則 [0,1]。
midpoint(f) = f(1//2)

@testset "Newton-Cotes quadrature: exactness degrees and exact polynomial errors" begin
    # 台形則: 定数・1 次 (アフィン) で exact。
    @test trapezoid(f0, 1) == 1
    @test trapezoid(f1, 1) == 1//2
    @test trapezoid(f1, 2) == 1//2

    # x^2: 台形則は過大評価 (凸関数)。合成則の誤差は T-I = 1/(6 n^2)。
    @test trapezoid(f2, 1) == 1//2
    @test trapezoid(f2, 2) == 3//8
    for n in 1:4
        @test trapezoid(f2, n) == 1//3 + 1//(6*n*n)
    end
    @test trapezoid(f2, 1) - 1//3 == 1//6
    @test trapezoid(f2, 2) - 1//3 == 1//24

    # 中点則: アフィン exact、x^2 は過小評価 M-I = -1/12。
    @test midpoint(f1) == 1//2
    @test midpoint(f2) == 1//4
    @test midpoint(f2) - 1//3 == -1//12

    # Simpson 則: 次数 3 以下 (1,x,x^2,x^3) で exact。
    for (f, k) in ((f0,0), (f1,1), (f2,2), (f3,3))
        @test simpson(f) == 1//(k+1)
    end
    # x^4 では Simpson 誤差: S=5/24, 真値 1/5, S-I=1/120 (過大)。
    @test simpson(f4) == 5//24
    @test simpson(f4) - 1//5 == 1//120

    @printf("Quadrature bridge: trapezoid x^2 n=1 T=%s err=%s, n=2 T=%s err=%s; midpoint x^2 err=%s; Simpson x^3 exact=%s, x^4 S=%s err=%s\n",
            string(trapezoid(f2,1)), string(trapezoid(f2,1)-1//3),
            string(trapezoid(f2,2)), string(trapezoid(f2,2)-1//3),
            string(midpoint(f2)-1//3),
            string(simpson(f3)), string(simpson(f4)), string(simpson(f4)-1//5))
end
