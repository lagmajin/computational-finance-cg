# julia --startup-file=no experiments/lp_strong_duality_bridge.jl
# OR/最適化: 線形計画の弱い/強い双対性・相補性スラックネス・シャドウ価格 exact core。
# リソース予算配分 (Neyman/MLMC パイロット sqrt(v/c), rr_optimal の Lagrange λ, risk parity/
# Markowitz/cov_shrink, EOQ/newsvendor, knapsack/maxflow, GPU タイム予算/Amdahl) を Lagrange
# 乗数・双対変数=資源の限界価値 (adjoint/シャドウ価格) で統合する。
#
# 注意: lp_holder_inequality.jl の "lp" は Lp ノルム/Hölder で、ここの線形計画 (linear programming)
# とは別。max_flow_min_cut はネットワーク行列の特殊な双対/カットで、本 core は一般 LP の
# 弱い双対 c'x<=y'Ax<=y'b、最適解での強い双対 c'x*=b y* (ギャップ0)、相補性スラックネス、
# 資源 b のシャドウ価格 dV/db=y* を小さな exact 連続 LP で検証する。
using Test

# 1 制約 2 活動のリソース配分 LP (連続, x>=0):
#   max 3 x1 + 2 x2  s.t. x1 + x2 <= b, x>=0。
# 資源あたり係数 c_i/a_i: 活動1=3/1=3 > 活動2=2/1=2 なので資源は活動1へ。b=1 で x*=(1,0), 目的3。
# 双対: min b y s.t. a1 y>=c1 (y>=3), a2 y>=c2 (y>=2), y>=0 -> y*=3, 双対目的 b y*=3。
c = (3, 2); a = (1, 1); b = 1
xstar = (1, 0); ystar = 3

primal_obj(x) = c[1]*x[1] + c[2]*x[2]
dual_obj(y) = b*y
Ax(x) = a[1]*x[1] + a[2]*x[2]
primal_feasible(x) = x[1] >= 0 && x[2] >= 0 && Ax(x) <= b + 1e-12
dual_feasible(y) = y >= 0 && y*a[1] >= c[1] && y*a[2] >= c[2]

# 弱い双対: 実行可能 x,y で c'x <= (A'y)'x = y'Ax <= y'b。
function weak_chain(x, y)
    cx = c[1]*x[1] + c[2]*x[2]
    yAx = y*(a[1]*x[1] + a[2]*x[2])
    yb = y*b
    return cx, yAx, yb
end

@testset "LP strong duality, complementary slackness, shadow price" begin
    # 最適解は実行可能。
    @test primal_feasible(xstar)
    @test dual_feasible(ystar)
    @test Ax(xstar) == b

    # 強い双対: primal 最大 = dual 最小 = 3 (ギャップ 0)。
    @test primal_obj(xstar) == 3
    @test dual_obj(ystar) == 3
    @test primal_obj(xstar) == dual_obj(ystar)

    # 弱い双対: 非最適な実行可能 primal 点と実行可能 dual y*=3 で c'x <= yAx <= yb=3。
    for x in ((0, 1), (1//2, 1//2), (1//4, 3//4))
        @test primal_feasible(x)
        cx, yAx, yb = weak_chain(x, ystar)
        @test cx <= yAx + 1e-12
        @test yAx <= yb + 1e-12
        @test yb == 3
        @test cx <= 3
    end

    # dual 実行可能性: y=3 は両制約を満たすが y=2 は a1 y=2 < c1=3 で実行不可能。
    @test dual_feasible(3)
    @test !dual_feasible(2)

    # 相補性スラックネス:
    # x1*>0 -> dual 制約1 は tight: y*a1 = c1 (3=3)。
    @test xstar[1] > 0 && ystar*a[1] == c[1]
    # dual 制約2 にスラック y*a2-c2=1>0 -> primal 変数 x2*=0 (CS: dual slack ⇒ primal zero)。
    slack2 = ystar*a[2] - c[2]
    @test slack2 == 1 && xstar[2] == 0
    # primal 資源制約が tight (Ax*=b) -> 双対変数 y*>0。
    @test Ax(xstar) == b && ystar > 0

    # シャドウ価格: 価値関数 V(b)=3b (全資源を活動1)。dV/db=3=y*; b=1->2 で目的 +3。
    V(bb) = 3bb
    @test V(1) == 3 && V(2) == 6
    @test V(2) - V(1) == ystar

    println("LP strong duality: max ", string(c[1]), "x1+", string(c[2]),
            "x2 s.t. x1+x2<=1 -> x*=(1,0), primal=3; dual y*=3, dual=3 (gap 0);")
    println("  CS: x1>0 & dual1 tight, dual2 slack=1 -> x2=0, resource tight -> y*>0; shadow price dV/db=3.")
end
