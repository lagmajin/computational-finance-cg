# julia --startup-file=no experiments/merton_credit_is_bridge.jl
# FE->CG/稀事象 IS 橋渡し: Merton 構造信用モデル (株式=資産コール, デフォルト・プット/CVA,
# 物理 vs リスク中立 PD, RN derivative/Esscher 傾斜) の離散 exact core。
#
# Merton (1974): 企業資産 V_T, 負債額面 K (ゼロクーポン, r_f), 満期 T。株式 E=(V_T-K)^+
# (=資産のコール), リスキー債務 D=min(V_T,K)=K-(K-V_T)^+, デフォルトは V_T<K。デフォルト・プット
# L=(K-V_T)^+ の現在価値が信用/CVA コンポーネント。put-call parity on firm value:
#   E - L = V_T - K  (コール - プット = フォワード),  E + D = V_T。
# 連続モデルの distance-to-default DD=(ln(V/K)+(μ-σ²/2)T)/(σ√T), RN PD=Φ(-DD), 信用スプレッドは
# Float/log/正規 CDF で Rational 化できないため、ここは離散 4 状態・r_f=0・T=1 の無裁定/測度変換
# バックボーンを exact 検証する (DD/Φ は概念のみ)。
#
# 稀事象 IS の核心: 物理 P ではデフォルトは稀 (PD_P=1/8)。リスク中立/IS 測度 Q は悪い状態へ
# dQ/dP=r を傾け (Esscher/RN derivative), デフォルト状態の尤度を ×4 にして Q では PD_Q=1/2 と
# 典型にする。RN derivative は平均 1 (E_P[r]=1)、デフォルト経路の P/Q 尤度 dP/dQ=1/r=1/4 は
# Lundberg 調整係数 r^u / zero-variance IS の q*∝pf / caustic 稀事象 IS と同じく有界で、
# 稀な tail 事象の IS 推定量の対数効率的な重みになる。
#
# exact toy: 状態 V_T∈{60,90,120,150}, K=100, r_f=0。物理 p=(1,1,6,8)/16 (PD_P=1/8,
# E_P[V]=1035/8 の正ドリフト)。RN/IS 傾斜 r=dQ/dP=(4,4,1,1/4) (悪いデフォルト2状態を ×4,
# 良い状態を 1/4)。平均1 は (1/16)4+(1/16)4+(6/16)1+(8/16)(1/4)=16/16。q=p*r=
# (1/4,1/4,3/8,1/8), Q デフォルト = 1/4+1/4=1/2。
#
# 区別: cramer_rao_bound.jl の Cramér-Rao は Fisher 情報の分散下限 (Cramér/Rao) で CVA/信用とは
# 別。lundberg_ruin_martingale_is_bridge.jl は保険の集合リスク/破産の指数マルチンゲールと IS
# 測度変換、breeden_litzenberger_bridge/put_call_parity/binomial_replication_rn は状態価格/RN
# 複製、esscher_tilt_is/rn_derivative_is/zero_variance_is/defensive_mixture_is/caustic_rare_event/
# tail_risk_floor/poisson_lecam_rare_hits は Esscher/RN/最適提案/防御混合/tail/稀事象 IS、
# gamblers_ruin_barrier/branching_extinction_galton_watson/expected_shortfall_var/
# cvar_coherent_subadditivity は破産/消滅/tail リスク (CVaR は CVA とは別物)。
# 注意: 4 状態・r_f=0・与えられた p/q の exact/toy。q は市場 CDS/債券価格に校正された RN 測度では
# なく Esscher 的 IS 傾斜の例。実信用/CVA は連続 lognormal V・DD/Φ・市場スプレッド・回収率/相関、
# 実 caustic/信用 tail の IS は高次元・重い裾で防御混合/tail floor とマルチ seed/CI・クラウド実測が
# 要る。Julia 1.13.5 フルパス --startup-file=no, stdlib/Rational のみ。
using Test, Printf

states = (60, 90, 120, 150)
K = 100
p = (1//16, 1//16, 6//16, 8//16)          # 物理 P
r = (4, 4, 1, 1//4)                        # RN derivative / IS 傾斜 dQ/dP
q = (1//4, 1//4, 3//8, 1//8)              # Q = p*r (Esscher-like tilt)

equity(s) = max(s-K, 0)                    # 株式 = 資産コール
default_put(s) = max(K-s, 0)               # デフォルト・プット L=(K-V)^+
risky_debt(s) = min(s, K)                  # D=K-L

@testset "Merton structural credit: capital structure, RN PD, Esscher IS tilt" begin
    # 確率測度の正規化と q=p*r, RN derivative 平均1。
    @test sum(p) == 1 && sum(q) == 1
    @test collect(q) == [p[i]*r[i] for i in 1:4]
    @test sum(p[i]*r[i] for i in 1:4) == 1          # E_P[dQ/dP]=Σq=1

    # 物理は稀なデフォルト, Q/IS 測度はデフォルト状態を ×4 に傾け PD を 1/8 -> 1/2 に。
    PD_P = p[1]+p[2]
    PD_Q = q[1]+q[2]
    @test PD_P == 1//8
    @test PD_Q == 1//2
    @test r[1] == r[2] == 4                          # デフォルト2状態の IS 尤度比
    @test q[1]/p[1] == q[2]/p[2] == 4

    # 資本構成のペイオフ恒等式 (状態ごと): E+D=V, D=K-L, E-L=V-K。
    for (i, s) in enumerate(states)
        E, L, D = equity(s), default_put(s), risky_debt(s)
        @test E == (s >= K ? s-K : 0)
        @test L == (s < K ? K-s : 0)
        @test E + D == s
        @test D == K - L
        @test E - L == s - K                         # コール - プット = フォワード
    end
    # 具体ペイオフ: 60,90 は E=0/L>0/D=s; 120,150 は E>0/L=0/D=K。
    @test [equity(s) for s in states] == [0, 0, 20, 50]
    @test [default_put(s) for s in states] == [40, 10, 0, 0]
    @test [risky_debt(s) for s in states] == [60, 90, 100, 100]

    # 無裁定 RN 価値 (r_f=0): E0=コール, P0=デフォルト・プット/CVA, D0=K-P0, V0=E_Q[V]。
    E0 = sum(q[i]*equity(states[i]) for i in 1:4; init=0//1)
    P0 = sum(q[i]*default_put(states[i]) for i in 1:4; init=0//1)
    D0_direct = sum(q[i]*risky_debt(states[i]) for i in 1:4; init=0//1)
    V0 = sum(q[i]*states[i] for i in 1:4; init=0//1)

    @test E0 == 55//4                                # (3/8)20+(1/8)50
    @test P0 == 25//2                                # (1/4)40+(1/4)10
    @test D0_direct == 175//2                        # Σ q min(V,K)
    @test D0_direct == K - P0                         # リスキー債務 = 額面 - デフォルト・プット
    @test E0 + D0_direct == V0                       # E + D = 資産価値
    @test V0 == 405//4
    # firm-value put-call parity: C0-P0 = V0 - K (r=0)。
    @test E0 - P0 == V0 - K                          # 55/4-25/2 = 5/4 = 405/4-100

    # LGD: Q デフォルトは 60/90 で条件付き 1/2,1/2; E[L|def]=25, P0=PD_Q*LGD。
    Q_60_given_def = q[1]/PD_Q
    Q_90_given_def = q[2]/PD_Q
    @test Q_60_given_def == Q_90_given_def == 1//2
    LGD_Q = Q_60_given_def*40 + Q_90_given_def*10
    @test LGD_Q == 25
    @test P0 == PD_Q * LGD_Q                          # 1/2 * 25 = 25/2

    # デフォルト経路の P/Q IS 尤度 dP/dQ=1/r=1/4 (両デフォルト状態)。RN derivative 平均1,
    # テールを ×4 に傾け Q でデフォルト典型 (1/2)、P の稀デフォルト (1/8) を IS でサンプル。
    @test 1/r[1] == 1/r[2] == 1//4
    @test PD_Q > PD_P
    @test r[1] == r[2] > 1 && r[4] < 1               # 悪い状態 up, 良い状態 down (Esscher 的単調)

    @printf("Merton/IS bridge: PD_P=%s PD_Q=%s, E0=%s P0(CVA)=%s D0=%s V0=%s, E+D=V and C-P=V-K hold; Esscher dQ/dP=(4,4,1,1/4), default-path P/Q weight 1/4\n",
            string(PD_P), string(PD_Q), string(E0), string(P0), string(D0_direct), string(V0))
end
