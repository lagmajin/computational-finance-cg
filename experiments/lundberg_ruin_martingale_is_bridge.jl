# julia --startup-file=no experiments/lundberg_ruin_martingale_is_bridge.jl
# FE->CG/稀事象 IS 橋渡し: Cramér-Lundberg 調整係数・指数マルチンゲールと Esscher 測度変換。
#
# 集合リスク/破産理論 (Cramér-Lundberg): 剩余 U_n = u + Σ Y_i は保険料収入と請求のランダムウォーク。
# ここでは exact Rational な 2 点増分 Y∈{+g, -l} を考える (g=1: 保険料/定常利得, l=2: 稀な大口請求)。
# P(+g)=p, P(-l)=q, 正のドリフト pg-ql>0 (保険会社は長期的に儲かるが稀に大損)。
#
# 調整係数の指数マルチンゲール: r=e^{-R}∈(0,1) (R は Lundberg 調整係数) が調整方程式
#   E[r^Y] = p r^g + q r^{-l} = 1
# の自明でない根 (r=1 が別にある)。このとき M_n = r^{U_n} は平均 1 の指数マルチンゲール。
# 根の構成: r,g,l を選ぶと p=(r^{-l}-1)/(r^{-l}-r^g), q=1-p。g=1,l=2,r=1/2 で
#   r^g=1/2, r^{-l}=4, p=(4-1)/(4-1/2)=6/7, q=1/7; ドリフト 6/7-2/7=4/7>0;
#   (6/7)(1/2)+(1/7)(4)=3/7+4/7=1 で調整方程式を exact 満たす。
#
# Lundberg 不等式 (オーバーシュート): 破産 τ={U≤0}, Uτ≤0 で r<1 ゆえ Mτ=r^{Uτ}≥1。
# 任意停止 (τ∧N) と N→∞ で ψ(u)=P(τ<∞) ≤ r^u=e^{-Ru}。-l の大口請求は U=1 から Uτ=-1 の
# オーバーシュートを生み Mτ=2>1 となるため bound は厳密でなく保守的 (±1 のオーバーシュートなし
# ランダムウォークでは Uτ=0, Mτ=1 で ψ=(q/p)^u の等式 = gamblers_ruin/optional_stopping_wald)。
#
# 希少事象 IS / Esscher 測度変換: 調整根の指数傾斜 dQ/dP|F_n = M_n/M0 = r^{U_n-u}=Π r^{Y_i} は
# 平均 1 の RN derivative/密度過程 (Esscher transform, E_P[r^Y]=1 が正規化)。1 ステップでは
# Q(+g)=r^g p, Q(-l)=r^{-l} q; この例では Q(+1)=3/7, Q(-2)=4/7 で Q のドリフトは負 (破産が典型)。
# Q で破産をサンプルし P/Q 尤度 dP/dQ=M0/Mτ=r^{u-Uτ} を重みにすると ψ=E_Q[1_ruin dP/dQ]。
# 破産経路の重みは r^{u-Uτ}≤r^u=e^{-Ru} に有界 (対数効率的稀事象 IS)。Esscher/zero-variance/
# RN-derivative/caustic 稀事象 IS (esscher_tilt_is, rn_derivative_is, zero_variance_is,
# defensive_mixture_is, caustic_rare_event, tail_risk_floor) と同じ指数測度変換・尤度比重みの骨格。
#
# 区別: cramer_rao_bound.jl の Cramér-Rao は Fisher 情報の不偏分散下限 (別 Cramér)。
# gamblers_ruin_barrier/optional_stopping_wald は ±1 の exact 破産確率/Wald マルチンゲールで
# 保険料-請求・オーバーシュート・IS 傾斜はない。esscher_tilt_is は汎用 IS 傾斜で Lundberg の
# 調整根・破産マルチンゲール bound を伴わない。compound_frequency_severity は頻度-規模モーメントで
# 破産/測度変換は別。ここは指数マルチンゲールによる破産 bound と希少事象 IS 測度変換の統合 core。
# 注意: 単純な 2 点・離散・既知 p,q の exact/toy。連続 compound Poisson 請求・動的保険料・推定誤差・
# 実 caustic/firefly の高次元 IS はクラウド Linux/Julia ランナー (--project=. GlassScene/BoxScene,
# Python 3.12) と実測が要る。Julia 1.13.5 フルパス --startup-file=no, stdlib/Rational のみ。
using Test, Printf

# r^U を負の U でも Rational のまま (r=1/2, U=-k -> 1/r^k)。
surplus_factor(r, U) = U >= 0 ? r^U : 1/(r^(-U))

@testset "Cramér-Lundberg adjustment root and exponential martingale" begin
    r = 1//2; g = 1; l = 2
    r_g = r^g                 # (1/2)^1 = 1/2
    r_l = r^l                 # (1/2)^2 = 1/4
    r_inv_l = 1/r_l           # r^{-l} = 4

    # 調整根の確率構成: p=(r^{-l}-1)/(r^{-l}-r^g), q=1-p。
    p = (r_inv_l - 1)/(r_inv_l - r_g)
    q = 1 - p
    @test r_g == 1//2 && r_inv_l == 4
    @test p == 6//7 && q == 1//7
    @test p*g - q*l == 4//7                       # 正の保険ドリフト

    # 調整方程式 E[r^Y]=p r^g + q r^{-l}=1 (r=1 の自明根でなく r=1/2 の非自明根)。
    @test p*r_g + q*r_inv_l == 1

    # 1 ステップ指数マルチンゲール E[M1]=M0, u=1。
    u = 1
    M0 = surplus_factor(r, u)                     # r^u = 1/2
    U_gain, U_loss = u+g, u-l                     # 2, -1
    M_gain = surplus_factor(r, U_gain)            # 1/4
    M_loss = surplus_factor(r, U_loss)            # r^{-1}=2 (オーバーシュート)
    @test M0 == 1//2 && M_gain == 1//4 && M_loss == 2
    E_M1 = p*M_gain + q*M_loss
    @test E_M1 == M0                              # 3/14 + 2/7 = 1/2

    # 密度過程 dQ/dP = M1/M0 = r^Y は平均 1 (Esscher 測度変換の RN derivative)。
    dQdP_gain = M_gain/M0                         # r^g = 1/2
    dQdP_loss = M_loss/M0                         # r^{-l} = 4
    @test dQdP_gain == r_g == 1//2
    @test dQdP_loss == r_inv_l == 4
    @test p*dQdP_gain + q*dQdP_loss == 1          # E_P[dQ/dP]=1

    # Esscher 傾斜 Q(y)=r^y P(y): 損失確率が 1/7 -> 4/7 に上がり Q ドリフトは負 (破産が典型)。
    Q_gain = r_g*p                                # 3/7
    Q_loss = r_inv_l*q                            # 4/7
    @test Q_gain == 3//7 && Q_loss == 4//7
    @test Q_gain + Q_loss == 1
    @test Q_gain < Q_loss
    @test Q_gain*g + Q_loss*(-l) == -5//7         # 負ドリフト

    # 即時大口損失の破産経路 u=1: P=1/7, Q=4/7, 停止時 Uτ=-1, Mτ=2。
    # IS 尤度 dP/dQ = M0/Mτ = r^{u-Uτ} = r^2 = 1/4 で r^u=1/2 に有界 (対数効率)。
    @test q == 1//7 && Q_loss == 4//7
    is_weight = M0/M_loss
    @test is_weight == 1//4
    @test is_weight == r^(u-U_loss)               # r^{1-(-1)}=r^2
    @test is_weight <= r^u                        # 1/4 <= 1/2

    # Lundberg 不等式 ψ(u) <= r^u; 即時損失 q が ψ の一部なので q <= ψ(1) <= r^1 (整合)。
    @test q <= r^u                                # 1/7 <= 1/2
    # オーバーシュート Uτ=-1<0, Mτ=2>1 で E[Mτ;ruin] > ψ となり bound は厳密でない。
    @test U_loss < 0 && M_loss > 1

    @printf("Lundberg/IS bridge: r=e^-R=%s p/gain=%s q/loss=%s drift=%s; E[r^Y]=1, M martingale; Q=(gain %s, loss %s) loss-typical; ruin IS weight %s <= r^u=%s (overshoot Mτ=%s>1)\n",
            string(r), string(p), string(q), string(p*g-q*l),
            string(Q_gain), string(Q_loss), string(is_weight), string(r^u), string(M_loss))
end

@testset "No-overshoot ±1 special case: exact gambler-ruin equality vs Lundberg inequality" begin
    # Y∈{+1,-1}, p>q, オーバーシュートなし。調整根 r*=q/p が p r + q/r=1 を満たす。
    p2, q2 = 2//3, 1//3
    r2 = q2/p2                                    # 1/2
    @test r2 == 1//2
    @test p2*r2 + q2/r2 == 1                      # 1/3 + (1/3)/(1/2)=1/3+2/3=1

    # -1 ステップは正の整数準備金からちょうど 0 に当たり Uτ=0, Mτ=r^0=1 (オーバーシュートなし)。
    # 任意停止 (非有界 horizon, 正ドリフト) で ψ(u)=(q/p)^u = gamblers_ruin/optional_stopping_wald。
    @test (q2/p2)^1 == 1//2
    @test (q2/p2)^2 == 1//4
    @test r2^1 == 1//2 && r2^2 == 1//4
    # 一般化 -l モデルは Uτ<0 のオーバーシュートで Mτ>1, ψ<r^u の不等式 (上等) になるのと対照的。
    @test surplus_factor(1//2, -1) == 2 > 1       # -2 損失のオーバーシュート例
end
