# julia --startup-file=no experiments/cobb_douglas_demand.jl
# Cobb-Douglas 効用 U=x^a y^b の予算制約 px+qy=I 下での最適需要 exact core。
# 一般に x*=a I/((a+b) px), y*=b I/((a+b) py)。a+b=1 で予算 shares が定数
# px x*/I=a, py y*/I=b になる (Cobb-Douglas の定数 share 性質)。
# CARA/prospect/FSD/Markowitz が不確実性下の選好・リスク/ポートフォリオなら、
# こちらは確定予算・2財の古典的消費者選択 (microeconomics)。
using Test, Printf

function cobb_douglas_demand(a, b, I, px, py)
    x = a*I / ((a+b)*px)
    y = b*I / ((a+b)*py)
    return x, y
end

@testset "Cobb-Douglas: constant budget-share optimal demand" begin
    # a=1/3, b=2/3, I=30, px=2, py=1 -> x*=5, y*=20。
    a, b = 1//3, 2//3
    I, px, py = 30, 2, 1
    x, y = cobb_douglas_demand(a, b, I, px, py)
    @test x == 5
    @test y == 20

    # 予算制約を使い切る。
    @test px*x + py*y == I

    # 定数予算 share: px x/I = a, py y/I = b (a+b=1)。
    @test px*x / I == a
    @test py*y / I == b
    @test a + b == 1

    # 対称 exponents a=b=1/2, px=py=1, I=30 -> x=y=15。
    xs, ys = cobb_douglas_demand(1//2, 1//2, 30, 1, 1)
    @test xs == ys == 15
    @test xs + ys == 30

    # 価格 px が上がると x* は減少 (需要曲線)。
    x_lo, _ = cobb_douglas_demand(a, b, I, 1, py)
    x_hi, _ = cobb_douglas_demand(a, b, I, 4, py)
    @test x_hi < x_lo

    # 所得 I に比例 (所得弾力性 1)。
    x1, y1 = cobb_douglas_demand(a, b, 30, px, py)
    x2, y2 = cobb_douglas_demand(a, b, 60, px, py)
    @test x2 == 2*x1 && y2 == 2*y1

    @printf("Cobb-Douglas: a=%s b=%s I=%s px=%s py=%s -> x*=%s y*=%s; shares px*x/I=%s=a, py*y/I=%s=b; budget exhausted\n",
            string(a), string(b), string(I), string(px), string(py),
            string(x), string(y), string(px*x/I), string(py*y/I))
end
