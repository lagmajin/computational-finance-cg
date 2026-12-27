# julia --startup-file=no experiments/lsm_continuation_rr_bridge.jl
# FE->CG 橋渡し (回帰 MC / 最適停止編): Longstaff-Schwartz (LSM) の継続価値回帰を exact Snell
# 包絡と種固定 MC で検証し、RR の状態依存 q・パイロット/adjoint 継続価値・制御変数 μ に接続する。
#
# optimal_stopping_american.jl は T=2 対称木の Snell 包絡を後ろ向き DP で exact 検算したが
# (コメントで LSMC に言及するのみで、経路回帰は未実装)、american_martingale_dual.jl はその双対上界
# を扱った。ここでは Longstaff-Schwartz 流の「経路をサンプルし、継続価値
#   C(s) = E[β^Δt * (最適な将来キャッシュフロー) | 現在状態 s]
# を基底関数の最小二乗回帰で推定し、即時行使 g(s) と比較して stop/continue を決める」回帰 MC を、
# 全 4 経路の exact 列挙 (母集団射影) と固定 seed の MC の両方で検証する。
#
# モデルは両ファイルと同一: S0=0, ±1 対称ステップ p=1/2, K=2 プット g(s)=max(2-s,0), β=9/10, T=2。
# t=1 の up S=+1 / down S=-1 の真の継続価値 (満期 t=2 の行使価値を β 割引):
#   cont_up   = β(g(2)+g(0))/2 = 9/10,  行使 g(+1)=1  -> 行使 (1 > 9/10)
#   cont_down = β(g(0)+g(-2))/2 = 27/10, 行使 g(-1)=3 -> 行使 (3 > 27/10)
# LSM は ITM の全経路 (up/down とも g>0) で Y=β g(S2) を基底 {1,S1} に回帰する。4 経路
# (uu,ud,du,dd, 各 1/4) の x=S1, y=β g(S2) は (1,0),(1,9/5),(-1,9/5),(-1,18/5)。水準が 2 状態で
# 基底 {1,S} は飽和するため、OLS 射影は水準平均 (真の条件付き期待=継続価値) を exact に復元する:
#   C_hat(s) = 9/5 - (9/10)s,  fit(+1)=9/10, fit(-1)=27/10 (= oracle)。
# 定数基底 {1} のみだとプール平均 9/5 に潰れ、up で fit 9/5 > 行使 1 となり oracle の「行使」を
# 誤って「継続」に反転させる (down は 3 > 9/5 で行使のまま)。基底/パイロット/adjoint の誤差が
# 継続価値推定と stop/continue 判断を歪める exact な縮図。
#
# FE <-> CG 対応辞書:
#   アメリカン/Bermudan の最適行使 (stop vs continue) = ロシアンルーレットの終了 (1-q) vs 生存 q
#     (optional_stopping_wald, rr_martingale_invariance の不偏性, optimal_stopping_american の
#     Snell, american_martingale_dual の上界)。
#   LSM の回帰継続価値 C(s) = rr_optimal.jl がパイロット推定する残り二次モーメント S_m と
#     q*=sqrt(λ w² S_m/(m+1))、conditional_rr.jl の z 層別条件二次モーメント/CMC、
#     rr_control_variate_bridge.jl の oracle 既知 μ (ゼロ分散 CV) とそのパイロット/adjoint 近似・
#     in-sample β (crossfit: pixel_pilot_crossfit) に対応。制御変数 β=Cov/Var
#     (control_variate_linear), hedge_ratio_basis_risk, credibility_shrinkage, cov_shrinkage_blue
#     も同じ「条件平均/ヘッジ比を標本から回帰・縮小推定」する FE 手法。
#   基底が張れば oracle 継続 (= 完全制御/zero-variance) を復元し、不足・プール・パイロット誤差は
#     rr_control_variate_bridge の残差 Var(F)/q と同じく判断誤差・分散として残る。
# 注意: 単純 T=2・対称木・ITM 全経路・母集団/大標本の exact/toy。このモデルは t=0 でも即時行使
#   V0=2 が最適なため t=1 の政策差は V0 には伝播しない (定数基底の誤りは up の継続シグナルを
#   9/10→9/5 に歪め t=1 判断を反転させるが V0 は 2 のまま)。より長い T・高次元・複数散乱・実トレーサ
#   の adjoint/価値駆動 RR・MIMC への影響はクラウド Linux/Julia ランナー
#   (JULIA_DEPOT_PATH=/workspace/.setup/depot, --project=. の GlassScene/BoxScene 実験) と実測が要る。
using Test, Printf, Random

beta = 9//10
K = 2//1
put(s) = max(K - s, 0//1)

# 4 経路 (uu,ud,du,dd), 各確率 1/4: (S0,S1,S2) と t=1 状態 x=S1。
paths = ((0, 1, 2), (0, 1, 0), (0, -1, 0), (0, -1, -2))
probs = (1//4, 1//4, 1//4, 1//4)
x = (1, 1, -1, -1)
g2 = map(p -> put(p[3]), paths)                 # 満期 t=2 の行使価値 (0,2,2,4)
Y = map(g -> beta*g, g2)                       # t=1 継続なら受ける β g(S2) = (0,9/5,9/5,18/5)

@testset "FE->CG bridge: exact Snell continuation and LSM population regression" begin
    # --- Snell 包絡 (optimal_stopping_american.jl と同一値) ---
    cont_up = beta*(put(2) + put(0))/2
    cont_dn = beta*(put(0) + put(-2))/2
    @test g2 == (0//1, 2//1, 2//1, 4//1)
    @test Y == (0//1, 9//5, 9//5, 18//5)
    @test cont_up == 9//10
    @test cont_dn == 27//10
    @test put(1) == 1//1 && cont_up < put(1)    # up: 行使 1 > 継続 9/10
    @test put(-1) == 3//1 && cont_dn < put(-1)  # down: 行使 3 > 継続 27/10
    V1u, V1d = put(1), put(-1)                  # 両 t=1 状態で行使
    cont_0 = beta*(V1u + V1d)/2
    V0 = max(put(0), cont_0)
    @test cont_0 == 9//5
    @test V0 == 2//1
    eu = beta^2 * (sum(g2)/4)
    @test eu == 81//50                          # ヨーロピアン PV
    @test V0 - eu == 19//50                     # 早期行使プレミアム

    # --- LSM 母集団 OLS: Y ~ 1 + S1 (ITM 全 4 経路, 基底 {1,S}) ---
    n = length(x)
    sx = sum(x); sx2 = sum(x.^2); sy = sum(Y); sxy = sum(x .* Y)
    @test (n, sx, sx2) == (4, 0, 4)
    @test sy == 36//5
    @test sxy == -18//5
    slope = (n*sxy - sx*sy)/(n*sx2 - sx^2)
    intercept = (sy - slope*sx)/n
    @test slope == -9//10
    @test intercept == 9//5

    fit_up = intercept + slope*(1)
    fit_dn = intercept + slope*(-1)
    @test fit_up == cont_up == 9//10            # 飽和基底が真の継続を exact 復元
    @test fit_dn == cont_dn == 27//10

    # 残差は 1 と S1 に直交 (OLS 正規方程式)。
    fit = [intercept + slope*xi for xi in x]
    resid = [Y[i] - fit[i] for i in 1:n]
    @test sum(resid) == 0
    @test sum(x .* resid) == 0

    # LSM 政策: 行使 if g(S1) > fit。up/down とも oracle と同じく「行使」。
    @test (put(1) > fit_up) == true
    @test (put(-1) > fit_dn) == true

    # --- 基底不足 (定数 {1} のみ): プール平均 9/5 に潰れ up の判断が反転 ---
    fit_const = sy/n
    @test fit_const == 9//5
    @test fit_const > put(1)                    # 誤って「継続」(oracle は 9/10 < 1 で行使)
    @test cont_up < put(1)                      # 真の継続は行使より小さい
    @test put(-1) > fit_const                   # down は 3 > 9/5 で行使のまま
    # この toy では t=0 が V0=2 で即行使のため V0 への伝播はない (t=1 の誤シグナルに留まる)。

    @printf("LSM continuation bridge: Snell cont up/down=%s/%s, OLS C(s)=%s%ss; spanning basis recovers oracle; const basis pools to %s and flips up decision; V0=%s (EU %s)\n",
            string(cont_up), string(cont_dn), string(intercept), string(slope),
            string(fit_const), string(V0), string(eu))
end

@testset "Seeded MC LSM: pathwise regression converges to Snell continuation" begin
    rng = MersenneTwister(20261227)
    N = 200_000
    b = 0.9; Kf = 2.0

    # 経路をサンプルし t=1 回帰ターゲット Y=β g(S2) を蓄積 (全経路 ITM: g(±1)>0)。
    cnt = 0; sx = 0.0; sx2 = 0.0; sy = 0.0; sxy = 0.0
    sumV1 = 0.0
    for _ in 1:N
        a = rand(rng) < 0.5 ? 1 : -1
        c = rand(rng) < 0.5 ? 1 : -1
        S1 = a
        S2 = a + c
        g1 = max(Kf - S1, 0.0)
        g2 = max(Kf - S2, 0.0)
        y = b*g2
        cnt += 1; sx += S1; sx2 += S1*S1; sy += y; sxy += S1*y
        # 回帰後に政策を決めるための t=1 行使価値平均 (up=1, down=3)。ここでは行使/継続を
        # 回帰係数確定後にまとめて評価するので、まず全 t=1 行使価値を集める。
        sumV1 += g1
    end

    slope = (cnt*sxy - sx*sy)/(cnt*sx2 - sx*sx)
    intercept = (sy - slope*sx)/cnt
    fit_up = intercept + slope*(+1)
    fit_dn = intercept + slope*(-1)

    @test isapprox(intercept, 1.8; atol=0.03)     # 9/5
    @test isapprox(slope, -0.9; atol=0.03)       # -9/10
    @test isapprox(fit_up, 0.9; atol=0.03)       # 9/10
    @test isapprox(fit_dn, 2.7; atol=0.03)       # 27/10

    # LSM 政策: up/down とも行使 (g=1,3; フィット 0.9,2.7)。up の 0.1 差は SE ~0.003 で安定。
    g_up, g_dn = 1.0, 3.0
    @test g_up > fit_up
    @test g_dn > fit_dn

    meanV1 = sumV1/cnt                           # ≈ (1+3)/2 = 2 (両状態で行使)
    cont0 = b*meanV1                             # t=0 継続価値 β E[V1] ≈ 1.8
    V0 = max(2.0, cont0)                         # t=0 は行使 2 が最適
    @test isapprox(meanV1, 2.0; atol=0.02)
    @test cont0 < 2.0
    @test V0 ≈ 2.0

    @printf("MC LSM N=%d: intercept=%.4f (1.8), slope=%.4f (-0.9), fit up/down=%.4f/%.4f (0.9/2.7), policy exercise both, cont0=%.3f, V0=%.2f\n",
            N, intercept, slope, fit_up, fit_dn, cont0, V0)
end
