# julia --startup-file=no experiments/kalman_ewma_identity.jl
# 定常 Kalman ゲインと EWMA 履歴重み beta の恒等式。
# ランダムウォーク状態 mu_t = mu_{t-1} + w (var Q), 観測 K_t = mu_t + v (var R)。
# EWMA e = beta e_prev + (1-beta) K は、このモデルの定常 Kalman フィルタと
# ゲイン 1-beta で一致する。beta* の静的 BLUE と急変時の beta 低減を単一の式で結ぶ。
using Test, Printf

function steady_state(Q, R)
    P = (Q + sqrt(Q^2 + 4*Q*R)) / 2          # 定常事前分散 (Riccati 正根)
    Kg = P / (P + R)                         # Kalman ゲイン
    beta = R / (P + R)                       # EWMA 履歴重み = 1 - Kg
    return P, Kg, beta
end

@testset "Kalman steady-state gain equals EWMA beta" begin
    for (Q, R) in ((0.01, 1.0), (1.0, 1.0), (10.0, 1.0), (100.0, 1.0))
        P, Kg, beta = steady_state(Q, R)
        # Riccati 固定点: P = P^+ + Q, P^+ = P R/(P+R)。
        Pplus = P*R/(P + R)
        @test isapprox(Pplus + Q, P; rtol=1e-10)
        # ゲインと EWMA 重みは相補。
        @test isapprox(Kg + beta, 1.0; atol=1e-12)
        @test isapprox(beta, R/(P+R); atol=1e-12)
        @test 0 < beta < 1
    end

    # Q->0 (静的平均): beta -> 1, 長い履歴 (定常 beta* -> 1/gbar^2 と同じ方向)。
    _, _, b_static = steady_state(1e-9, 1.0)
    @test b_static > 0.999
    # Q 大 (速い跳躍): beta -> 0, 現在サンプル追従 (急変時の beta 低減の原理)。
    _, _, b_fast = steady_state(1e4, 1.0)
    @test b_fast < 1e-3

    # ノートの遮蔽切替モデルで経験的に最良だった固定 0.9 は Q/R ~ 0.01 に対応。
    _, _, b_slow = steady_state(0.01, 1.0)
    @test isapprox(b_slow, 0.905; atol=5e-3)

    # beta は Q (プロセスノイズ/非定常度) に関して単調減少。
    betas = [steady_state(q, 1.0)[3] for q in (0.01, 0.1, 1.0, 10.0)]
    @test all(diff(betas) .< 0)

    @printf("Q/R=0.01 -> beta=%.3f (fixed 0.9 EWMA); Q->0 beta->1, Q large beta->0\n", b_slow)
end
