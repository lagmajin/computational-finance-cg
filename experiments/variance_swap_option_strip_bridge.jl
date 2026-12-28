# julia --startup-file=no experiments/variance_swap_option_strip_bridge.jl
# FE->MC/デリバティブ橋渡し: モデルフリー分散スワップ / オプションストリップ複製 exact core。
#
# Breeden-Litzenberger (breeden_litzenberger_bridge.jl) がバタフライ第二差分で状態価格/Arrow
# 証券を抜き出したのに対し、ここはその Arrow/バタフライと同じオプション断面で「分散/対数契約の
# エクスポージャを静的に複製する」Carr-Madan / Demeterfi-Derman-Kamal-Zou のモデルフリー分散
# レプリケーションの離散・無裁定バックボーンを検証する。
#
# 連続の有名結果: 分散スワップの変動脚 log 収益二乗和 (実現分散/quadratic variation) は、
# 満期 T・フォワード F・カット κ のもと log 契約と OTM オプションの重み 2/K^2 ストリップで
# 複製できる (Carr-Madan spanning: F(S)=F(κ)+F'(κ)(S-κ)+∫ F''(K)(K-S)^+ dK [K<κ] +
# ∫ F''(K)(S-K)^+ dK [K>κ]; log 契約 F=ln S で F''=-1/K^2, 分散複製の |F''|=2/K^2)。
# モデルフリー分散 σ²_MF = (2/T) Σ (ΔK/K²) e^{rT} Q(K) - (1/T)(F/K0-1)²。
#
# ここは連続の ln/積分/年率化/Float を数値評価するのではなく、離散グリッド S,K∈{1..5},
# ΔK=1, r=0, T=1, フォワード F=E^Q[S]=3=κ=K0 で forward 補正項 0 のもと、以下を exact Rational で
# 検証する (ln 自体は超越で Rational 化できないが、複製の離散無裁定/ストリップ価格/Arrow  spanning
# はすべて Rational で閉じる):
#   1. put-call parity P(K)=C(K)-F+K (r=0) を put/call を別々のペイオフ期待値から計算して検算。
#   2. ATM F=K=3 で C(3)=P(3)=1/2 (フォワード=権利行使価格)。
#   3. BL バタフライ B_j=C(j-1)-2C(j)+C(j+1) は状態 j に 1 を払う Arrow で価格 p_j (df=1,Δ=1)。
#   4. OTM オプション (K<F は put, K>F は call, K=F は ATM call=put) の 2/K² 重みストリップの
#      価格 V_mf=Σ w_K Q(K) は、その満期ペイオフ H(s)=Σ w_K qpay(K,s) の RN 期待 Σ p_s H(s)
#      と一致 (無裁定複製; ストリップはバタフライ/Arrow の静的ポートフォリオ)。V_mf>0。
#
# FE <-> CG/MC 対応: 実現分散/log 契約のモデルフリー複製は、MC の経路分散・ESS/Kish 重み縮退・
# Var×Cost 効率 (rr_path_variance_ess_bridge, kish_ess_weight_degeneracy, is_ess_identity,
# mcmc_autocorr_ess)、GARCH/分散比 (garch_volatility, variance_ratio_test)、ギリシャ/測度変換
# (greeks_pathwise_lrm, rn_derivative_is, zero_variance_is) の「分散/二次変動」を、状態価格と
# オプション重みで静的に hedge/複製するデリバティブ側の古典。BL/put-call/binomial 複製
# (breeden_litzenberger_bridge, put_call_parity, binomial_replication_rn) と同じ無裁定・
# Arrow-Debreu  spanning の上に、2/K² の分散ストリップ重みと quadratic variation を追加する。
# 注意: 5 状態・ΔK=1・r=0 の離散 exact/toy。実際のモデルフリー implied variance は OTM の
# put/call 分割・ΔK_i の不均一グリッド・e^{rT}/2T 年率化・forward 補正・連続補間と ln を要し、
# ここはその離散無裁定バックボーンの検証であって市場データの implied vol 表面や分散スワップ
# 実約定価格の校正ではない。Julia 1.13.5 フルパス --startup-file=no, stdlib/Rational のみ。
using Test, Printf

states = [1, 2, 3, 4, 5]
p = (1//8, 1//4, 1//4, 1//4, 1//8)          # 対称 RN 分布, E[S]=3=F
F = sum(p[s]*states[s] for s in eachindex(states); init=0//1)
@assert F == 3

call_payoff(s, K) = max(s-K, 0)
put_payoff(s, K)  = max(K-s, 0)
call(K) = sum(p[s]*call_payoff(states[s], K) for s in eachindex(states); init=0//1)
put(K)  = sum(p[s]*put_payoff(states[s], K)  for s in eachindex(states); init=0//1)

Ks = 1:5
C = Dict{Int,Rational}(); P = Dict{Int,Rational}()
for K in Ks
    C[K] = call(K)
    P[K] = put(K)
end

Δ = 1
w(K) = 2*Δ//(K*K)                            # モデルフリー分散ストリップ重み 2ΔK/K² (r=0,T=1)

# OTM/ATM オプション選択: K<F は OTM put, K>=F は call (K=F は ATM, C=P at forward)。
Q(K) = K < F ? P[K] : C[K]
function qpay(K, s)
    if K < F
        put_payoff(s, K)                     # OTM put (K-s)^+
    else
        call_payoff(s, K)                    # OTM/ATM call (s-K)^+; K=F では C=P
    end
end

@testset "Model-free variance strip: parity, butterfly=Arrow, static replication" begin
    # フォワード F=3, 対称 RN。
    @test F == 3

    # 1) put-call parity (r=0): P(K)=C(K)-F+K を put/call 別計算で検算。
    for K in Ks
        @test P[K] == C[K] - F + K
    end
    # ATM F=K=3 で C=P=1/2 (フォワード=権利行使価格)。
    @test C[3] == P[3] == 1//2

    # 2) BL バタフライ B_j=C(j-1)-2C(j)+C(j+1) は状態 j に Δ=1 を払う Arrow, 価格 p_j。
    for j in 2:4
        B = C[j-1] - 2*C[j] + C[j+1]
        @test B == p[j]
        for s in states
            bf = call_payoff(s, j-1) - 2*call_payoff(s, j) + call_payoff(s, j+1)
            @test bf == (s == j ? 1 : 0)
        end
    end

    # 3) 2/K² ストリップ重みは正・単調減少 (log 契約 F''=1/K² の分散複製重み)。
    @test all(w(K) > 0 for K in Ks)
    @test w(1) == 2 && w(2) == 1//2 && w(3) == 2//9
    @test w(1) > w(2) > w(3) > w(4) > w(5)

    # 4) モデルフリー分散ストリップ価格 = OTM/ATM オプションの加重和。
    V_mf = sum(w(K)*Q(K) for K in Ks; init=0//1)
    # その満期ペイオフ H(s)=Σ w_K qpay(K,s) の RN 期待 = 状態価格による静的複製価格。
    H(s) = sum(w(K)*qpay(K, s) for K in Ks; init=0//1)
    V_term = sum(p[i]*H(states[i]) for i in eachindex(states); init=0//1)

    # 無裁定: ストリップの市場価格はその満期ペイオフの RN 期待と exact 一致 (バタフライ/Arrow
    # の線形ポートフォリオとして静的複製)。フォワード補正項は F=κ0=3 で 0。
    @test V_mf == V_term
    @test V_mf > 0
    # 各状態で H(s) は有限・非負 (OTM オプションのロングのみからなる分散ストリップ)。
    for s in states
        @test H(s) >= 0
    end

    @printf("Model-free variance strip: F=%s, C(1..5)=%s, P(1..5)=%s, V_mf=Σ 2/K² Q(K)=%s (>0), equals RN expected strip payoff (static butterfly/Arrow replication)\n",
            string(F), string([C[K] for K in Ks]), string([P[K] for K in Ks]), string(V_mf))
end
