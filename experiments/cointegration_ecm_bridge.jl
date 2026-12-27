# julia --startup-file=no experiments/cointegration_ecm_bridge.jl
# FE->CG 橋渡し (時系列/計量経済編): 共和分・誤差訂正 (Engle-Granger / ペアトレード) の exact core。
#
# 2 つの I(1) 系列 x_t (共通ランダムウォーク傾向) と y_t が長期関係 y_t = β x_t + z_t で結ばれ、
# 残差スプレッド z_t が定常 AR(1) z_t = φ z_{t-1} + ε_t (|φ|<1) に従うとき、x,y は共和分
# (cointegrated) し共和分ベクトル (1,-β)。誤差訂正モデル (ECM) 表現:
#   Δy_t = β Δx_t - α (y_{t-1} - β x_{t-1}) + ε_t,   α = 1-φ  (誤差訂正の速さ)。
# これは Engle-Granger 共和分検定とペアトレード (開いたスプレッドは平均回帰して収束する賭け) の骨格。
#
# exact toy: β=1, φ=α=1/2, 共通傾向の歩 ξ_t とスプレッド撹乱 ε_t は独立な Rademacher ±1 (平均0・分散1),
# z0=x0=y0=0。スプレッド分散は Var z_t = (1-φ^{2t})/(1-φ²) = (4/3)(1-4^{-t}) で有界 (定常)、
# 共通傾向 x_t=Σξ_i は I(1) で Var x_t=t (非定常)。y=x+z も I(1) だが y-x=z は定常。
#
# FE <-> CG 対応 (時系列履歴の再利用・CRN・ヘッジ):
#   現フレーム/経路の推定 Y と再投影した履歴 X は、ゆっくり変動する放射輝度という共通傾向の周りの
#   2 つの測定。その差スプレッド Z=Y-βX は、照明/遮蔽が安定な間は平均回帰する再投影・測定ノイズ
#   (= 共和分した定常残差)。ECM の訂正速さ α は履歴混合・Kalman/EWMA・credibility 縮小の調整ゲイン
#   (kalman_ewma_identity, credibility_shrinkage, history_chain の定常 β*→1/ḡ², paired_history_rb)、
#   共和分/ヘッジ係数 β は CRN/制御変数/ペア履歴の最適ヘッジ比 Cov/Var
#   (crn_paired_difference, control_variate_linear, hedge_ratio_basis_risk,
#   total_covariance_decomposition)。ペアトレードの「スプレッド収束への賭け」は対偶/CRN・履歴再利用の
#   対応に、共和分の崩壊 (運動・遮蔽切替・照明変化で Z が非定常になり β,α が不安定化) は
#   findings.md §5 の実測 (実トレーサの時間対偶は運動下で ρ>0・効率<1、独立履歴フレーム C≈0、
#   穏やかな遮蔽ゲート β×0.5-0.7 が最良で強リセットは最悪) = ペアトレードの「共和分崩壊での損失」
#   と同じ警告に対応する。
# 注意: 2 步・φ=1/2・Rademacher の代数/exact 検算で、実価格データや実レンダラの時系列ではない。
#   共和分は長い同期履歴を要する長期統計的性質で構造変化で崩れ、対偶/CRN/履歴再利用の利得は
#   大サンプル・実トレーサで中立化しうる (docs/findings.md)。GlassScene/BoxScene・MIMC 実測は
#   クラウド Linux/Julia ランナー (JULIA_DEPOT_PATH=/workspace/.setup/depot, --project=. , Python 3.12)。
using Test, Printf

@testset "FE->CG bridge: cointegration, error correction, and CRN/history hedge ratio" begin
    phi = 1//2
    alpha = 1 - phi
    beta = 1//1
    @test alpha == 1//2

    # --- 定常スプレッド z AR(1): 平均回帰モーメント ---
    # z_t = phi z_{t-1} + eps, eps iid ±1 (var1), z0=0 -> E z_t=0,
    # Var z_t = sum phi^{2j} = (1-phi^{2t})/(1-phi^2) = (4/3)(1-4^{-t}), 極限 4/3。
    varz(t) = (4//3)*(1 - (1//4)^t)
    @test varz(1) == 1//1
    @test varz(2) == 5//4
    @test varz(3) == 21//16
    @test varz(4) == 85//64
    @test varz(4) < 4//3                       # 単調に定常分散 4/3 へ収束 (有界)
    # 条件付き平均回帰: E[Δz | z_{t-1}=z] = -(1-phi) z = -alpha z。
    zprev = 1//1
    Ez_t = phi*zprev                           # E[z_t | z_{t-1}=1]
    @test Ez_t == 1//2
    @test Ez_t - zprev == -alpha*zprev == -1//2

    # --- 共通傾向 x は I(1) ランダムウォーク, y=x+z; z⊥x でスプレッドは定常 ---
    # t=2 の傾向 x2=ξ1+ξ2 ∈ {-2,0,2}, 確率 1/4,1/2,1/4 -> Var x2=2 (一般に Var x_t=t)。
    @test (1//4)*(-2)^2 + (1//2)*0^2 + (1//4)*(2)^2 == 2
    @test varz(2) == 5//4 && varz(2) < 2       # スプレッド水準の分散は t=2 でも有界
    # z は ε のみ, x は ξ のみに依存し ε⊥ξ, z0=0 -> z⊥x。Var y2 = Var x2 + Var z2。
    @test 2 + varz(2) == 13//4

    # --- ECM 経路恒等式を構造経路で exact 検算 ---
    # x0=z0=y0=0; (ξ1,ε1)=(+1,+1), (ξ2,ε2)=(-1,-1)。
    x0 = 0; z0 = 0//1; y0 = 0//1
    xi1, eps1 = 1, 1
    x1 = x0 + xi1
    z1 = phi*z0 + eps1
    y1 = beta*x1 + z1
    @test x1 == 1 && z1 == 1//1 && y1 == 2//1
    dx1 = x1 - x0
    dy1 = y1 - y0
    ecm1 = beta*dx1 - alpha*(y0 - beta*x0) + eps1   # z0=y0-βx0=0
    @test dy1 == 2//1 && ecm1 == dy1

    xi2, eps2 = -1, -1
    x2 = x1 + xi2
    z2 = phi*z1 + eps2
    y2 = beta*x2 + z2
    @test x2 == 0 && z2 == -1//2 && y2 == -1//2
    dx2 = x2 - x1
    dy2 = y2 - y1
    zlag = y1 - beta*x1                        # 共和分残差 z1 = y1 - β x1
    @test zlag == z1 == 1//1
    ecm2 = beta*dx2 - alpha*zlag + eps2        # Δy = βΔx - α z_{t-1} + ε
    @test dx2 == -1 && dy2 == -5//2
    @test ecm2 == dy2                          # -1 - 1/2 - 1 = -5/2

    # --- 短期ヘッジ/CRN 比率 β*=Cov(Δx,Δy)/Var(Δx)=1 と完全平方最小化 ---
    # Δy=Δx+Δz, Δx=ξ と Δz=-α z_prev+ε は独立 (ξ⊥ε,z_prev)。t=2 で Var Δz = 1+α² = 5/4。
    Var_dx = 1                                 # Var ξ
    Var_dz = 1 + alpha^2                       # ε2 var1 + α² ε1 var1 = 5/4
    @test Var_dz == 5//4
    Cov_dx_dy = Var_dx + 0                     # Cov(Δx,Δz)=0
    bstar = Cov_dx_dy/Var_dx
    @test bstar == 1
    # Var(Δy - b Δx) = (1-b)² Var Δx + Var Δz (交差項 0); b=1 で最小。
    var_hedged = b -> (1-b)^2*Var_dx + Var_dz
    @test var_hedged(1) == 5//4
    @test var_hedged(0) == 9//4
    @test var_hedged(2) == 9//4
    @test var_hedged(1) < var_hedged(0)
    @test var_hedged(1) < var_hedged(2)

    @printf("Cointegration/ECM bridge: stationary spread z AR(1) phi=1/2 Var z_t=(4/3)(1-4^-t)->4/3 vs I(1) trend Var x_t=t; ECM path-verified dy1=2 dy2=-5/2; CRN/hedge beta*=1 minimizes spread variance (5/4 < 9/4)\n")
end
