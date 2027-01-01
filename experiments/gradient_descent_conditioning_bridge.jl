# julia --startup-file=no experiments/gradient_descent_conditioning_bridge.jl
# 最適化/機械学習: 最急降下 (GD) の収束と条件数・学習率の exact core。
# rr_neural_surrogate_study.jl が閉じた最小二乗読み出し (ELM 風) だったのに対し、ここは
# ニューラル網/読み出しの反復学習で基本となる勾配降下の収束率を、対角二次形式で Rational 検証。
#
# f(x)=1/2 Σ κ_i x_i² (最小点 0), 勾配 ∇f_i=κ_i x_i。固定学習率 α の GD:
#   x_i^{t+1}=x_i^t - α κ_i x_i^t = (1-α κ_i) x_i^t。
# 安定条件は |1-α κ_max|<1 ⇒ 0<α<2/κ_max。条件数 κ=M/m (固有値 m..M) が大きいほど
# 最適 α*=2/(m+M) での誤差縮小率 q=(κ-1)/(κ+1) が 1 に近づき収束が遅い。
# 実ニューラル損失は非凸・確率的・ミニバッチだが、二次形式はその局所曲率・前処理/正規化の
# 役割と、学習率の発散/減速を説明する決定論バックボーン。
using Test

quad_obj(x, κ) = (1//2)*sum(κ[i]*x[i]^2 for i in eachindex(x))
gd_step(x, κ, α) = ntuple(i -> (1-α*κ[i])*x[i], length(x))  # Tuple を返し Tuple リテラルと要素比較

@testset "Gradient descent on diagonal quadratic: exact iterates, stability, conditioning" begin
    κ = (1, 4)                 # 曲率 (条件数 4)
    α = 1//4                   # α κ_max = 1 < 2 で安定
    x0 = (4, 4)

    # 1 ステップ: coord1 factor 3/4 -> 3, coord2 factor 0 -> 0。
    x1 = gd_step(x0, κ, α)
    @test x1 == (3, 0)
    # 2 ステップ: coord1 3*(3/4)=9/4, coord2 は 0 のまま。
    x2 = gd_step(x1, κ, α)
    @test x2 == (9//4, 0)

    # 閉形式 x_t = x0 (1-ακ)^t を 2 ステップで確認。
    @test x2[1] == 4*(1-α*κ[1])^2
    @test x2[2] == 4*(1-α*κ[2])^2

    # 目的関数は単調減少 (40 -> 9/2 -> 81/32)。
    f0, f1, f2 = quad_obj(x0, κ), quad_obj(x1, κ), quad_obj(x2, κ)
    @test f0 == 40
    @test f1 == 9//2
    @test f2 == 81//32
    @test f0 > f1 > f2

    # 勾配更新 x - α∇f と一致 (∇f_i=κ_i x_i)。
    gx = (κ[1]*x0[1], κ[2]*x0[2])
    @test (x0[1]-α*gx[1], x0[2]-α*gx[2]) == x1

    # 学習率が大きすぎると発散: α=1 (α κ_max=4>2), coord2 factor 1-4=-3。
    α_bad = 1
    xb = gd_step(x0, κ, α_bad)
    @test xb == (0, -12)                 # coord1 1-1=0, coord2 4*(1-4)=-12
    @test abs(xb[2]) > abs(x0[2])        # 振動・拡大
    @test quad_obj(xb, κ) == 288 > f0    # 目的関数も増加

    # 条件数による最適縮小率 q=(κ-1)/(κ+1): κ=1 ->0, 4 ->3/5, 16 ->15/17 (悪条件ほど 1 に近い)。
    qcond(kappa) = (kappa-1)//(kappa+1)
    @test qcond(1) == 0
    @test qcond(4) == 3//5
    @test qcond(16) == 15//17
    @test qcond(1) < qcond(4) < qcond(16)

    # 安定条件: α κ_max < 2 (かつ α>0)。α=1/4,κmax=4 は |1-1|=0<1; α=1 は |1-4|=3>1。
    @test abs(1-α*κ[2]) < 1
    @test abs(1-α_bad*κ[2]) > 1

    println("GD quadratic κ=(1,4), α=1/4: x (4,4)->(3,0)->(9/4,0), f 40->9/2->81/32 monotone;")
    println("  α=1 diverges (0,-12), f=288; condition contraction q: κ1=0, κ4=3/5, κ16=15/17 (ill-conditioned slow).")
end
