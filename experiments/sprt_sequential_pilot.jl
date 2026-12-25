# julia --startup-file=no experiments/sprt_sequential_pilot.jl
# Wald SPRT (逐次確率比検定) の exact core: パイロットのヒットを逐次に見て早期停止する。
# 金融の逐次検定/品質管理・信用監視 (Wald 1945) と同じ構造で、CG の深いレベルが
# 「本当に active か (rare hit がある) / inactive か」をパイロットで見分ける問題に対応する。
# tail_risk_floor.jl / hoeffding_sample_complexity.jl が固定本数の下限を与えるのに対し、
# SPRT は証拠が強いとき早期に停止してサンプルを節約し、弱いときは継続する。
# EVPI/EVSI (evpi_evsi_pilot_value.jl) が情報の価値を与え、SPRT はその情報を逐次に消費する停止則。
using Test, Printf

# Bernoulli(p) の尤度比（対数）: H1: p1 vs H0: p0。
# Lambda_n = k*log(p1/p0) + (n-k)*log((1-p1)/(1-p0))
log_lr(k, n, p1, p0) = k * log(p1 / p0) + (n - k) * log((1 - p1) / (1 - p0))

# Wald 閾値 (A: H1 採択, B: H0 採択)。alpha=type I, beta=type II。
wald_A(alpha, beta) = (1 - beta) / alpha
wald_B(alpha, beta) = beta / (1 - alpha)

# 逐次判定: :accept_h1, :accept_h0, :continue
function sprt_decide(k, n, p1, p0, alpha, beta)
    llr = log_lr(k, n, p1, p0)
    logA = log(wald_A(alpha, beta))
    logB = log(wald_B(alpha, beta))
    if llr >= logA
        return :accept_h1, llr, logA, logB
    elseif llr <= logB
        return :accept_h0, llr, logA, logB
    else
        return :continue, llr, logA, logB
    end
end

# 期待サンプル数の Wald 近似 (ASN)。
function asn_approx(p_true, p1, p0, alpha, beta)
    logA = log(wald_A(alpha, beta))
    logB = log(wald_B(alpha, beta))
    mu = p_true * log(p1 / p0) + (1 - p_true) * log((1 - p1) / (1 - p0))  # E[log LR step]
    if mu > 0
        # H1 が真に近い: 主に上側へ到達。power ~ 1-beta
        L = 1 - beta
        return (L * logA + (1 - L) * logB) / mu
    elseif mu < 0
        # H0 が真に近い: 主に下側へ到達。type I ~ alpha
        L = alpha
        return (L * logA + (1 - L) * logB) / mu
    else
        return Inf
    end
end

@testset "Wald SPRT sequential pilot stopping" begin
    # 深いレベルの例: H0 p0=0.0005 (ほぼ inactive) vs H1 p1=0.01 (active)。
    # alpha=beta=0.05。
    p0, p1 = 0.0005, 0.01
    alpha, beta = 0.05, 0.05
    A = wald_A(alpha, beta)
    B = wald_B(alpha, beta)
    @test isapprox(A, 19.0; atol=1e-12)
    @test isapprox(B, 1/19; atol=1e-12)

    # 1) 早期ヒット: 最初の数本で hit が出ると H1 側へ強く跳ぶ。
    # k=1 hit at n=1: llr = log(p1/p0) = log(20) ~ 2.996 > log(19)=2.944
    d1, llr1, logA, logB = sprt_decide(1, 1, p1, p0, alpha, beta)
    @test isapprox(llr1, log(20); atol=1e-12)
    @test llr1 > logA
    @test d1 == :accept_h1

    # 2) ゼロヒット継続: n=1, k=0 は llr=log((1-p1)/(1-p0)) ~ -0.00955 でまだ境界内。
    d0, llr0, _, _ = sprt_decide(0, 1, p1, p0, alpha, beta)
    @test isapprox(llr0, log((1 - p1) / (1 - p0)); atol=1e-12)
    @test d0 == :continue
    @test logB < llr0 < logA

    # 3) ゼロヒットが続くと下側境界を跨いで H0 採択（inactive と判断して pilot を打ち切れる）。
    #    n_step = log((1-p1)/(1-p0)) < 0 なので n* = ceil(log(B) / log((1-p1)/(1-p0))).
    n_step = log((1 - p1) / (1 - p0))
    @test n_step < 0
    n_cross = ceil(Int, log(B) / n_step)  # log(B) negative, n_step negative -> ratio positive
    dN, llrN, _, _ = sprt_decide(0, n_cross, p1, p0, alpha, beta)
    dN1, llrN1, _, _ = sprt_decide(0, n_cross - 1, p1, p0, alpha, beta)
    @test dN == :accept_h0
    @test dN1 == :continue
    @test llrN <= log(B)
    @test llrN1 > log(B)
    @test n_cross == 309  # 期待される固定比較: 約 309 本のゼロヒットで H0 側停止

    # 4) 閾値の意味（Wald の誤り確率制御）: A=(1-beta)/alpha, B=beta/(1-alpha)。
    #    alpha=beta=0.05 で A=19, B=1/19。alpha を小さくすると A は増え（H1 採択により強い証拠が必要）、
    #    B は減る（H0 採択にもより強い証拠が必要）ので ASN は増える。
    A2 = wald_A(0.01, 0.01)
    B2 = wald_B(0.01, 0.01)
    @test A2 == 99.0
    @test isapprox(B2, 1/99; atol=1e-12)
    @test A2 > A
    @test B2 < B

    # 5) ASN（Wald 近似）: H0 真（p_true=p0）なら早く下に落ちる。H1 真なら早く上に跳ぶ。
    asn_h0 = asn_approx(p0, p1, p0, alpha, beta)
    asn_h1 = asn_approx(p1, p1, p0, alpha, beta)
    asn_mid = asn_approx(0.002, p1, p0, alpha, beta) # 中間 p では drift が小さく長引く
    @test asn_h0 > 0
    @test asn_h1 > 0
    @test asn_h0 < 400   # ~309 の決定論ゼロヒットと整合する規模
    @test asn_h1 < 200   # active なら固定 299 より大幅に少ない（Wald 近似 ~129）
    @test asn_mid > asn_h0
    @test asn_mid > asn_h1

    # 6) 固定本数との対比: tail-risk floor (p=0.01, alpha_err=0.05) は miss<=0.05 に 299 本要る。
    #    SPRT は H0 側（inactive）なら ~309 本ゼロヒットで停止し規模は同等だが、
    #    active(p1) なら 1 ヒット目で即停止できる（逐次の利点）。
    fixed_floor = ceil(Int, log(0.05) / log(1 - p1))
    @test fixed_floor == 299
    @test n_cross >= 299 - 20   # 同オーダー（H0 停止は固定 floor と整合）
    @test n_cross <= 320

    @printf("SPRT p0=%.4f p1=%.2f alpha=beta=0.05: A=%.0f B=1/19; 1-hit@n=1 -> %s (llr=%.3f); zero-hit crosses H0 at n=%d (fixed floor p1 @5%%=%d); ASN(p0)=%.1f ASN(p1)=%.1f ASN(mid)=%.1f\n",
            p0, p1, A, d1, llr1, n_cross, fixed_floor, asn_h0, asn_h1, asn_mid)
end
