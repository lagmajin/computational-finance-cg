# julia --startup-file=no experiments/breeden_litzenberger_bridge.jl
# FE->CG/MC 橋渡し: Breeden-Litzenberger 状態価格密度 (バタフライ・スプレッドによる RN 密度抽出)。
#
# 権利行使価格 K のコール価格 C(K)=E^Q[(S_T-K)^+]。Breeden-Litzenberger (1978):
#   ∂²C/∂K² = e^{-rT} q(K)   (割引 RN 密度; フォワード/undiscounted なら q(K))。
# 離散グリッド S,K∈{...,K-Δ,K,K+Δ,...} では、バタフライ・スプレッド
#   1 個ロング C(K-Δ), 2 個ショート C(K), 1 個ロング C(K+Δ)
# の満期ペイオフは、グリッド上では S=K のとき Δ, それ以外 0 (三角の離散デルタ)。よって Δ で割った
# (1/Δ) バタフライは中心状態 K に 1 を払う Arrow-Debreu 証券で、その価格 (= コール価格の第二差分/Δ)
# が状態価格 = RN 確率 (undiscounted) になる:
#   q(K) = [C(K-Δ) - 2 C(K) + C(K+Δ)] / Δ。
# これは binomial_replication_rn (2状態の RN 確率・1オプション複製) や put_call_parity (静的
# C-P=S-PV(K)) と違い、権利行使価格の断面から全状態の密度/Arrow 価格を抜き出す結果。
#
# exact toy: 状態 S∈{1,2,3}, Δ=1, 権利行使 K=0..4, RN 確率 p=(1/4,1/2,1/4), r=0 (フォワード)。
# C(K)=Σ_s p_s max(s-K,0): C(0)=E[S]=2, C(1)=1, C(2)=1/4, C(3)=C(4)=0。
# 第二差分/Δ: K=1 で 2-2+1/4=1/4=p1, K=2 で 1-1/2+0=1/2=p2, K=3 で 1/4=p3。Σp=1, バタフライ価格≥0
# (コール価格の凸性, ノーアービトラージ)。割引 df 付きなら C_df=df C, バタフライは Arrow 状態価格
# ψ=df p を復元し Σψ=df (無リスク債券価格), RN 確率 p=ψ/df。
#
# FE <-> CG/MC 対応: 市場価格 (コール断面) からバタフライ/Arrow 証券で RN/提案密度を合成する
# Breeden-Litzenberger は、パイロット標本・混合更新から IS 提案 q を推定する MC と同じ「ペイオフで
# 重み付けた状態密度の構成」。zero_variance_is (q*∝p f), rn_derivative_is / esscher_tilt_is
# (RN derivative dQ/dP = 尤度比/IS 重み), ce_mixture_update / ce_multiexit_mixture (エリート標本から
# の交差エントロピー混合提案), binomial_replication_rn / put_call_parity / greeks_pathwise_lrm
# (デリバティブ無裁定・測度変換), caustic_rare_event (稀事象 IS) と同じ RN/IS/尤度比の骨格。
# Arrow/バタフライは状態依存 IS 重み・RN derivative の離散的な構成ブロックで、バタフライ価格≥0・
# Σp=1 は IS 重みの非負・正規化と同じ無裁定/確率測度の条件。
# 注意: 離散グリッド・r=0 フォワード・既知 RN 分布の exact/toy。実オプションは権利行使価格が粗く
# 補間・ノイズ・bid-ask があり、RN(Q) と物理(P) は異なる (IS の測度変換)。CG 側の提案密度推定は
# パイロット MC と高次元・実トレーサ (クラウド Linux/Julia, --project=. GlassScene/BoxScene,
# Python 3.12) が要る。Julia 1.13.5 フルパス --startup-file=no, stdlib/Rational のみ。
using Test, Printf

states(n) = collect(1:n)
call_price(p, K) = sum(p[s] * max(states(length(p))[s] - K, 0) for s in eachindex(p); init=0//1)

function build_calls(p; df=1//1)
    n = length(p)
    Dict{Int,Rational}([K => df*call_price(p, K) for K in 0:n+1])
end

# Δ=1 の (1/Δ) バタフライ = C(K-1)-2C(K)+C(K+1); 中心状態 K に 1 を払う Arrow 証券価格。
butterfly_arrow(call, K) = call[K-1] - 2*call[K] + call[K+1]

# バタフライ満期ペイオフ (1,-2,1 個, 権利行使 K-1,K,K+1)。
bf_payoff(S, K) = max(S-(K-1), 0) - 2*max(S-K, 0) + max(S-(K+1), 0)

@testset "Breeden-Litzenberger: discrete butterfly is Arrow security, recovers RN probs" begin
    # バタフライ満期ペイオフはグリッド上で中心 S=K のとき Δ=1, それ以外 0 (離散デルタ)。
    @test [bf_payoff(S, 2) for S in 1:3] == [0, 1, 0]
    @test bf_payoff(1, 1) == 1   # 中心 K=1, S=1: (1-0)^+ =1, 他 0
    @test bf_payoff(3, 3) == 1

    p = (1//4, 1//2, 1//4)
    call = build_calls(p)

    # 直接計算したコール価格 (undiscounted): C0=E[S]=2, C1=1, C2=1/4, C3=C4=0。
    @test call[0] == 2
    @test call[1] == 1
    @test call[2] == 1//4
    @test call[3] == 0
    @test call[4] == 0

    # 第二差分/Δ が各状態の RN 確率 (= Arrow 価格, r=0) を exact 復元。
    @test butterfly_arrow(call, 1) == 1//4
    @test butterfly_arrow(call, 2) == 1//2
    @test butterfly_arrow(call, 3) == 1//4

    # 一般の p でも復元は恒等的に成立 (グリッド上バタフライが離散デルタ)。
    for pp in ((1//4, 1//2, 1//4), (1//6, 1//2, 1//3), (2//5, 1//5, 2//5))
        c = build_calls(pp)
        n = length(pp)
        rec = [butterfly_arrow(c, j) for j in 1:n]
        @test rec == collect(pp)
        @test sum(rec) == 1
        @test all(x >= 0 for x in rec)
        # コール価格の凸性 = 全バタフライ価格 ≥ 0 (ノーアービトラージ)。
        @test all(c[K-1] - 2*c[K] + c[K+1] >= 0 for K in 1:n)
        # コールは権利行使価格について非増加。
        @test all(c[K] >= c[K+1] for K in 0:n)
    end

    @printf("BL bridge r=0: C(0..4)=%s; butterfly/Delta recovers RN p=(%s,%s,%s), sum=1, convex no-arb\n",
            string([call[K] for K in 0:4]),
            string(butterfly_arrow(call,1)), string(butterfly_arrow(call,2)), string(butterfly_arrow(call,3)))
end

@testset "Breeden-Litzenberger with discount: Arrow state prices sum to bond, p = psi/df" begin
    p = (1//4, 1//2, 1//4)
    df = 4//5                          # 離散 r=1/4 の割引ファクタ 1/(1+r)
    call_df = build_calls(p; df=df)    # C_df(K)=df E[(S-K)^+]

    psi = [butterfly_arrow(call_df, j) for j in 1:3]   # Arrow-Debreu 状態価格 df*p
    @test psi == [df*1//4, df*1//2, df*1//4]
    @test psi == [1//5, 2//5, 1//5]
    @test sum(psi) == df               # Σ Arrow 価格 = 無リスク割引債価格 e^{-rT}

    # RN 確率は Arrow 価格を df で割ったもの (ψ=df p)。
    p_rec = psi ./ df
    @test p_rec == collect(p)
    @test sum(p_rec) == 1

    @printf("BL discount df=%s: Arrow prices psi=(%s,%s,%s), sum=%s=bond; RN p=psi/df recovered\n",
            string(df), string(psi[1]), string(psi[2]), string(psi[3]), string(sum(psi)))
end
