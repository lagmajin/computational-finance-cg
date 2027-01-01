# julia --startup-file=no experiments/finite_difference_error_bridge.jl
# FE->CG/数値解析 橋渡し: 有限差分微分の打ち切り誤差を exact Rational で。
#
# レイトレーサでは法線・ray differential・テクスチャフィルタ・勾配ベース path guiding/最適化、
# FE では PDE/随伴/勾配検証に数値微分を使う。前進差分は滑らかな関数で O(h)、中央差分は O(h^2)。
# ここでは多項式 f=x^2, x^3 の x=1 で誤差と次数を Rational 厳密に検算する。
# 注意: delta_method_ratio.jl は統計の delta 法 (分散伝播) で、ここの決定論的打ち切り誤差とは別。
# 実浮動小数点では h を小さくし過ぎると桁落ち (丸め誤差) が効き、complex-step はその cancellation を
# 避けられる (別トピック)。本コアは無限精度 Rational で truncation error の次数だけを扱う。
using Test, Printf

f2(x) = x*x
f3(x) = x*x*x

# 前進 / 中央 差分 (x は点、h は刻み)。
forward_diff(f, x, h) = (f(x+h) - f(x))/h
central_diff(f, x, h) = (f(x+h) - f(x-h))/(2*h)

@testset "Finite differences: exact truncation errors and convergence order" begin
    # f=x^2, f'(1)=2: 前進 = 2+h (誤差 h), 中央 = 2 (2 次以下で厳密)。
    @test forward_diff(f2, 1, 1//4) == 9//4
    @test forward_diff(f2, 1, 1//4) - 2 == 1//4
    @test forward_diff(f2, 1, 1//8) - 2 == 1//8
    @test (forward_diff(f2, 1, 1//8) - 2) == (forward_diff(f2, 1, 1//4) - 2)//2  # O(h): h 半減で誤差半減
    @test central_diff(f2, 1, 1//4) == 2
    @test central_diff(f2, 1, 1//8) - 2 == 0

    # f=x^3, f'(1)=3: 前進誤差 = 3h+h^2, 中央誤差 = h^2。
    @test forward_diff(f3, 1, 1//4) == 61//16
    @test forward_diff(f3, 1, 1//4) - 3 == 13//16
    @test forward_diff(f3, 1, 1//4) - 3 == 3*(1//4) + (1//4)^2
    @test forward_diff(f3, 1, 1//8) - 3 == 3*(1//8) + (1//8)^2   # 25/64
    @test central_diff(f3, 1, 1//4) == 49//16
    @test central_diff(f3, 1, 1//4) - 3 == 1//16
    @test central_diff(f3, 1, 1//8) - 3 == 1//64
    @test (central_diff(f3, 1, 1//8) - 3) == (central_diff(f3, 1, 1//4) - 3)//4  # O(h^2): h 半減で誤差 1/4

    @printf("Finite-difference bridge: f=x^2 fwd err(h=1/4)=%s (halves with h), central err=0; f=x^3 central err(h=1/4)=%s -> h=1/8 %s (quarters)\n",
            string(1//4), string(1//16), string(1//64))
end
