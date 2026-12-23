# 履歴混合の一般 β* 式の検証 (Issue #5)
#
# 推定 (1-β)K + βY、E[K] = μ、C = Cov(K,Y)、b = E[Y] - μ のとき
#   β* = clamp((Var(K) - C)/(Var(K) + Var(Y) - 2C + b²), 0, 1)
# が MSE 最小を与えるか、小さな同時分布の全列挙で確かめる。
# C = b = 0 なら β* = V_K/(V_K + V_Y) (従来式) に戻る。
#
#   julia --startup-file=no experiments/history_covariance.jl

using Test
using Printf
using Statistics
using Random

function beta_formula(K, Y, p)
    mK = sum(p .* K)
    mY = sum(p .* Y)
    mu = mK
    VK = sum(p .* (K .- mK) .^ 2)
    VY = sum(p .* (Y .- mY) .^ 2)
    C = sum(p .* (K .- mK) .* (Y .- mY))
    b = mY - mu
    return clamp((VK - C) / (VK + VY - 2C + b^2), 0.0, 1.0)
end

function mse_beta(K, Y, p, beta)
    mu = sum(p .* K)
    return sum(p .* ((1 - beta) .* K .+ beta .* Y .- mu) .^ 2)
end

@testset "一般 β* 式の全列挙検証" begin
    cases = [
        ("独立 (C=0, b=0)", [0.0, 1.0, 2.0], [0.5, 1.2, 1.5], fill(1 / 3, 3)),
        ("正の相関", [0.0, 1.0, 2.0], [0.1, 1.0, 2.5], fill(1 / 3, 3)),
        ("負の相関", [0.0, 1.0, 2.0], [2.5, 1.0, 0.1], fill(1 / 3, 3)),
        ("バイアスあり", [0.0, 1.0, 2.0], [1.5, 2.0, 2.8], fill(1 / 3, 3)),
        ("両方あり", [0.0, 1.0, 2.0], [2.0, 1.2, 0.3], fill(1 / 3, 3)),
    ]
    @printf("%-14s %8s %10s %10s\n", "ケース", "β* (式)", "argmin", "MSE(式)")
    for (name, K, Y, p) in cases
        bs = beta_formula(K, Y, p)
        grid = 0.0:0.001:1.0
        mses = [mse_beta(K, Y, p, beta) for beta in grid]
        amin = grid[argmin(mses)]
        @printf("%-14s %8.3f %10.3f %10.3e\n", name, bs, amin, mse_beta(K, Y, p, bs))
        @test abs(amin - bs) <= 0.002
    end

    # C = b = 0 なら従来式に戻る (Y を K と同じ平均の定数にする)
    K = [0.0, 1.0, 2.0]
    Y = [0.5, 1.2, 1.5]
    p = fill(1 / 3, 3)
    mK = sum(p .* K)
    mY = sum(p .* Y)
    VK = sum(p .* (K .- mK) .^ 2)
    C = sum(p .* (K .- mK) .* (Y .- mY))
    @test !isapprox(C, 0; atol = 1e-12)
    Yzero = repeat([mK], 3) # b = 0, Var(Y) = 0, C = 0
    @test beta_formula(K, Yzero, p) == 1.0
end

# 同一標本から β を選ぶと in-sample の MSE は楽観的になる。
# 真のパラメータでの MSE (out-of-sample) と比べて測る。
@testset "同一標本からの β 選択バイアス" begin
    rng = Xoshiro(1)
    VK = 1.0
    VH = 1.0
    g = 2.0
    beta_true = VK / (VK + g^2 * VH)
    mse_true(b) = (1 - b)^2 * VK + b^2 * g^2 * VH
    @printf("\n%8s %12s %12s %12s\n", "n", "oracle", "out-of-sample", "in-sample")
    for n in (100, 1000, 10_000)
        R = 200
        m_out = 0.0
        m_in = 0.0
        for _ in 1:R
            K = randn(rng, n)
            H = randn(rng, n)
            Y = g .* H
            mK = mean(K)
            mY = mean(Y)
            vK = var(K)
            vY = var(Y)
            c = cov(K, Y)
            b = mY - mK
            bh = clamp((vK - c) / (vK + vY - 2c + b^2), 0.0, 1.0)
            m_out += mse_true(bh)
            m_in += (1 - bh)^2 * vK + bh^2 * vY + 2 * bh * (1 - bh) * c + bh^2 * b^2
        end
        @printf("%8d %12.4f %12.4f %12.4f\n", n, mse_true(beta_true), m_out / R,
                m_in / R)
        # out-of-sample は oracle より悪くない程度、in-sample は oracle 以下 (楽観的)
        @test m_out / R >= mse_true(beta_true) - 1e-6
        @test m_in / R <= mse_true(beta_true) + 1e-2
    end
end

# 短い履歴の交差モーメント推定: 直近 T 個の (K, Y) から β̂ を更新し続ける
@testset "短い履歴の交差モーメント推定" begin
    rng = Xoshiro(2)
    VK = 1.0
    VH = 1.0
    g = 2.0
    beta_true = VK / (VK + g^2 * VH)
    mse_true(b) = (1 - b)^2 * VK + b^2 * g^2 * VH
    nstream = 20_000
    Ks = randn(rng, nstream)
    Hs = randn(rng, nstream)
    Ys = g .* Hs
    @printf("\n%6s %14s %12s\n", "T", "MSE(短履歴)", "oracle")
    for T in (10, 30, 100)
        m = 0.0
        cnt = 0
        for t in T:nstream
            Kw = @view Ks[t - T + 1:t]
            Yw = @view Ys[t - T + 1:t]
            mK = mean(Kw)
            mY = mean(Yw)
            vK = var(Kw)
            vY = var(Yw)
            c = cov(Kw, Yw)
            b = mY - mK
            den = vK + vY - 2c + b^2
            bh = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
            m += mse_true(bh)
            cnt += 1
        end
        @printf("%6d %14.4f %12.4f\n", T, m / cnt, mse_true(beta_true))
        @test m / cnt >= mse_true(beta_true) - 1e-6
    end
end

# SVGF/NRD 比較用の指標定義 (理想化した時間的蓄積 e_t = (1-β)K_t + β·e_{t-1})
#   定常MSE  : 収束後の mean((e_t - μ_t)²)
#   残像     : ステップ変化直後 20 フレームの最大二乗誤差
#   時間差誤差: mean((Δe_t - Δμ_t)²) (真の変化をどれだけ追えるか)
# 必要状態量: 固定βなら β のみ、適応なら直近 T 個の (K, Y) の交差モーメント。
@testset "SVGF/NRD 比較用の指標 (理想化 TAA)" begin
    rng = Xoshiro(3)
    T0 = 100
    nfr = 200
    VK = 1.0
    mus = [t < T0 ? 1.0 : 2.0 for t in 1:nfr]
    @printf("\n%-12s %12s %12s %12s\n", "ポリシー", "定常MSE", "残像(最大)", "時間差誤差")
    for (name, fixed, adaptive) in (("固定 0.5", 0.5, false), ("固定 0.9", 0.9, false),
                                   ("適応 (T=30)", 0.0, true))
        Ks = mus .+ sqrt(VK) .* randn(rng, nfr)
        es = zeros(nfr)
        Ys = zeros(nfr)
        es[1] = Ks[1]
        for t in 2:nfr
            Ys[t] = es[t - 1]
            beta = fixed
            if adaptive
                lo = max(2, t - 30)
                Kw = @view Ks[lo:t]
                Yw = @view Ys[lo:t]
                vK = var(Kw)
                vY = var(Yw)
                c = cov(Kw, Yw)
                b = mean(Yw) - mean(Kw)
                den = vK + vY - 2c + b^2
                beta = den > 1e-12 ? clamp((vK - c) / den, 0.0, 0.95) : 0.5
            end
            es[t] = (1 - beta) * Ks[t] + beta * Ys[t]
        end
        steady = mean((es[(T0 + 50):end] .- mus[(T0 + 50):end]) .^ 2)
        ghost = maximum((es[T0:(T0 + 20)] .- mus[T0:(T0 + 20)]) .^ 2)
        terr = mean((diff(es[(T0 + 50):end]) .- diff(mus[(T0 + 50):end])) .^ 2)
        @printf("%-12s %12.4f %12.4f %12.4f\n", name, steady, ghost, terr)
        @test steady >= 0 && ghost >= 0 && terr >= 0
    end
end

# 検査レイの費用対効果: 毎フレーム r 本の追加 K サンプルで Var(K) を推定し直す
# (残像ステップつき時系列、T=30 窓、コスト = 1 + r、5 シードで平均)
@testset "検査レイの費用対効果" begin
    T0 = 100
    nfr = 400
    mus = [t < T0 ? 1.0 : 2.0 for t in 1:nfr]
    extras = (0, 1, 2, 4)
    mses = zeros(length(extras), 5)
    for (ri, extra) in enumerate(extras), seed in 1:5
        rng = Xoshiro(seed)
        Ks = mus .+ randn(rng, nfr)
        es = zeros(nfr)
        es[1] = Ks[1]
        for t in 2:nfr
            Yw = es[max(1, t - 30):(t - 1)]
            Kw = @view Ks[max(2, t - 30):t]
            ex = mus[t] .+ randn(rng, extra)
            allK = vcat(collect(Kw), ex)
            vK = var(allK)
            vY = var(Yw)
            c = 0.0
            b = mean(Yw) - mean(allK)
            den = vK + vY - 2c + b^2
            bh = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
            es[t] = (1 - bh) * Ks[t] + bh * es[t - 1]
        end
        mses[ri, seed] = mean((es[(T0 + 50):end] .- mus[(T0 + 50):end]) .^ 2)
    end
    @printf("\n%8s %18s %14s\n", "検査レイ", "MSE (5 シード平均)", "MSE×(1+r)")
    for (ri, extra) in enumerate(extras)
        m = mean(mses[ri, :])
        se = std(mses[ri, :]) / sqrt(5)
        @printf("%8d %12.4f ± %4.4f %14.4f\n", extra, m, se, m * (1 + extra))
        @test m * (1 + extra) >= 0
    end
end

# 履歴が現在と標本を共有する場合 (C 大): H_t = 直近 m 個の K の平均
@testset "共有標本の履歴 (C 大)" begin
    rng = Xoshiro(6)
    n = 100_000
    K = randn(rng, n)
    for m in (1, 2, 3)
        H = [mean(@view K[max(1, t - m + 1):t]) for t in 1:n]
        VK = var(K)
        VH = var(H)
        C = cov(K, H)
        b = 0.0
        den = VK + VH - 2C + b^2
        bs = den > 1e-12 ? clamp((VK - C) / den, 0.0, 1.0) : 0.5
        grid = 0.0:0.01:1.0
        mses = [mean(((1 - x) .* K .+ x .* H) .^ 2) for x in grid]
        amin = grid[argmin(mses)]
        @printf("m=%d: C=%.3f, VH=%.3f, 式 β*=%.2f, argmin=%.2f, MSEのばらつき=%.1e\n",
                m, C, VH, bs, amin, maximum(mses) - minimum(mses))
        if den > 1e-12
            @test abs(amin - bs) <= 0.02
        else
            # 履歴 = 現在 の退化ケース: MSE は β に依らない
            @test maximum(mses) - minimum(mses) < 1e-12
        end
    end
end

# 空間再利用のバイアス: 隣接画素 d の履歴は b ≈ 勾配 k × d を持つ
@testset "空間再利用のバイアス (β* への影響)" begin
    @printf("\n%6s %10s %10s %12s %12s\n", "d", "b", "β*", "MSE(β*)", "MSE(0)")
    for d in (0.0, 0.25, 0.5, 1.0, 2.0)
        b = 1.0 * d
        bs = clamp(1.0 / (1.5 + b^2), 0.0, 1.0) # V=1, VH=0.5, C=0
        mse(beta) = (1 - beta)^2 + beta^2 * (0.5 + b^2)
        @printf("%6.2f %10.3f %10.3f %12.4f %12.4f\n", d, b, bs, mse(bs), mse(0.0))
        @test mse(bs) <= mse(0.0) + 1e-12
    end
    # 実スケール: 画素内勾配 ~1.3e-3/単位、V_K ~1e-4
    k = 1.3e-3
    V = 1e-4
    dcross = sqrt(V) / k
    @printf("実スケール: 勾配 %.1e, V_K %.1e → b² = V になる距離 d ≈ %.1f\n", k, V,
            dcross)
    @test dcross > 1
end

# 推定 g の誤差が β と MSE に与える影響: ĝ = 1 + 0.5(2B-m)/m, B ~ Bin(m, 1/2)
@testset "g の推定誤差が β に与える影響" begin
    VK = 1.0
    VH = 0.5
    mu = 1.0
    @printf("\n%8s %12s %12s %12s\n", "m", "プラグイン", "oracle", "固定 0.5")
    for m in (4, 16, 64)
        sig2 = 0.25 / m
        bo = VK / (VK + VH + mu^2 * sig2)
        mses = zeros(3)
        for B in 0:m
            p = binomial(m, B) / 2.0^m
            gh = 1 + 0.5 * (2B - m) / m
            den = VK + gh^2 * VH
            bp = den > 0 ? VK / den : 0.5
            mses[1] += p * ((1 - bp)^2 * VK + bp^2 * (gh^2 * VH + mu^2 * (gh - 1)^2))
            mses[2] += p * ((1 - bo)^2 * VK + bo^2 * (gh^2 * VH + mu^2 * (gh - 1)^2))
            mses[3] += p * (0.25 * VK + 0.25 * (gh^2 * VH + mu^2 * (gh - 1)^2))
        end
        @printf("%8d %12.5f %12.5f %12.5f\n", m, mses...)
        # 実測では ĝ に適応するプラグイン版が平均分散を使う版より良く、固定 0.5 は最悪
        @test mses[1] <= mses[3] + 1e-12
    end
end

# 短い履歴 vs 画素近傍の統計: タイルの素朴な分散は勾配を二重計上する
@testset "短い履歴 vs 画素近傍の統計" begin
    rng = Xoshiro(7)
    V = 1.0
    k = 0.5
    N = 8
    R = 20_000
    est_t = zeros(R)
    est_s = zeros(R)
    est_d = zeros(R)
    for r in 1:R
        mu = k .* (0:(N - 1))
        Kj = mu .+ sqrt(V) .* randn(rng, N)
        K0 = mu[1] .+ sqrt(V) .* randn(rng, 4)
        est_t[r] = var(K0) # 同一画素の短い履歴
        est_s[r] = var(Kj) # 近傍タイル (勾配込み)
        est_d[r] = mean((Kj[3:end] .- 2 .* Kj[2:(end - 1)] .+ Kj[1:(end - 2)]) .^ 2) / 6
    end
    @printf("\n%-12s %10s %10s\n", "推定法", "平均", "標準誤差")
    for (name, e) in (("履歴 T=4", est_t), ("タイル素朴", est_s), ("タイル差分", est_d))
        @printf("%-12s %10.3f %10.3f\n", name, mean(e), std(e) / sqrt(R))
    end
    @printf("真値 V = %.1f\n", V)
    @test abs(mean(est_t) - V) < 0.05
    @test mean(est_s) > V + 1.0 # 勾配で大きく過大
    @test abs(mean(est_d) - V) < 0.05
end

# 履歴とタイル統計の併用: 逆分散の重みで組み合わせる
@testset "履歴とタイル統計の併用" begin
    rng = Xoshiro(8)
    V = 1.0
    k = 0.5
    N = 8
    T = 4
    R = 20_000
    e1 = zeros(R)
    e2 = zeros(R)
    e3 = zeros(R)
    # 理論分散: 履歴の標本分散 2V²/(T-1)、2階差分の平均 2V²/(N-2) (近似)
    w1 = 1 / (2 * V^2 / (T - 1))
    w2 = 1 / (2 * V^2 / (N - 2))
    for r in 1:R
        mu = k .* (0:(N - 1))
        Kj = mu .+ sqrt(V) .* randn(rng, N)
        K0 = mu[1] .+ sqrt(V) .* randn(rng, T)
        v1 = var(K0)
        v2 = mean((Kj[3:end] .- 2 .* Kj[2:(end - 1)] .+ Kj[1:(end - 2)]) .^ 2) / 6
        e1[r] = (v1 - V)^2
        e2[r] = (v2 - V)^2
        e3[r] = ((w1 * v1 + w2 * v2) / (w1 + w2) - V)^2
    end
    @printf("\n%-10s %12s\n", "推定法", "MSE")
    for (name, e) in (("履歴のみ", e1), ("タイルのみ", e2), ("併用", e3))
        @printf("%-10s %12.4f\n", name, mean(e))
    end
    @test mean(e3) < mean(e1)
    @test mean(e3) < mean(e2)
end

# SVGF 型のランニングモーメント (m1, m2) から β* に必要な分散を取り出す検算
@testset "ランニングモーメントの検算" begin
    rng = Xoshiro(9)
    n = 10_000
    x = randn(rng, n)
    # 等重み窓: m1 = mean(x), m2 = mean(x²) → 不偏分散 = n/(n-1) (m2 - m1²)
    m1 = mean(x)
    m2 = mean(x .^ 2)
    @test isapprox(m2 - m1^2, var(x) * (n - 1) / n; atol = 1e-12)
    # 指数的忘却 (SVGF): m1 ← (1-a) m1 + a x, m2 ← (1-a) m2 + a x²
    a = 0.1
    e1 = 0.0
    e2 = 0.0
    for v in x
        e1 = (1 - a) * e1 + a * v
        e2 = (1 - a) * e2 + a * v * v
    end
    # 定常状態では e2 - e1² は E[x²] - E[x]² の推定 (平滑化された分散)
    @printf("\n指数忘却: m1 = %.4f, m2 = %.4f, m2 - m1² = %.4f (真値 1.0)\n", e1,
            e2, e2 - e1^2)
    @test abs((e2 - e1^2) - 1.0) < 0.5
end

# 遮蔽切替の時系列: 可視性がマルコフ的に切り替わる
@testset "遮蔽切替の時系列" begin
    rng = Xoshiro(11)
    nfr = 2_000
    mutrue = 1.0
    vis = ones(nfr)
    for t in 2:nfr
        vis[t] = rand(rng) < 0.1 ? 1.0 - vis[t - 1] : vis[t - 1]
    end
    K = [vis[t] * (mutrue + randn(rng)) for t in 1:nfr]
    targets = vis .* mutrue

    function run_policy(beta_fixed, adaptive, mode = "none")
        e = zeros(nfr)
        e[1] = K[1]
        sp = 0.0
        sm = 0.0
        for t in 2:nfr
            beta = beta_fixed
            sig = sqrt(max(var(@view K[max(1, t - 30):(t - 1)]), 1e-12))
            if adaptive
                lo = max(1, t - 30)
                Kw = @view K[lo:(t - 1)]
                Yw = @view e[lo:(t - 1)]
                vK = var(Kw)
                vY = var(Yw)
                c = cov(Kw, Yw)
                b = mean(Yw) - mean(Kw)
                den = vK + vY - 2c + b^2
                beta = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
            end
            if mode == "threshold"
                if abs(K[t] - e[t - 1]) > 2 * sig
                    beta = 0.0
                end
            elseif mode == "cusum"
                z = K[t] - e[t - 1]
                sp = max(0.0, sp + z - 0.5 * sig)
                sm = max(0.0, sm - z - 0.5 * sig)
                if sp > 5 * sig || sm > 5 * sig
                    beta = 0.0
                    sp = 0.0
                    sm = 0.0
                end
            elseif mode == "vis"
                # 可視性は K から直接観測できる (不可視なら K = 0)
                beta = 0.9
                if t > 1 && ((K[t] != 0) != (K[t - 1] != 0))
                    beta = 0.0
                end
            elseif mode == "gentle"
                beta = (t > 1 && ((K[t] != 0) != (K[t - 1] != 0))) ? 0.9 * beta_fixed :
                       0.9
            elseif mode == "replace"
                beta = 0.9
                if t > 1 && ((K[t] != 0) != (K[t - 1] != 0))
                    e[t] = K[t]
                    continue
                end
            elseif mode == "adapt_f"
                beta = 0.9
                if t > 1 && ((K[t] != 0) != (K[t - 1] != 0))
                    lo2 = max(1, t - 50)
                    toggles = count(j -> j > lo2 && ((K[j] != 0) != (K[j - 1] != 0)),
                                    lo2:t)
                    rate = toggles / (t - lo2 + 1)
                    (aa, bb) = adapt_params[]
                    beta = 0.9 * clamp(aa - bb * rate, 0.3, 0.7)
                end
            end
            e[t] = (1 - beta) * K[t] + beta * e[t - 1]
        end
        err = (e .- targets) .^ 2
        return (mse = mean(err), ghost = maximum(err))
    end

    @printf("\n%12s %12s %12s\n", "ポリシー", "MSE", "最大誤差")
    adapt_params = Ref((0.7, 2.0))
    for (name, bf, ad, mode) in (("固定 0.5", 0.5, false, "none"),
                                ("固定 0.9", 0.9, false, "none"),
                                ("適応 β*", 0.0, true, "none"),
                                ("適応+閾値", 0.0, true, "threshold"),
                                ("適応+CUSUM", 0.0, true, "cusum"),
                                ("vis 検出", 0.9, false, "vis"),
                                ("vis→β×0.3", 0.3, false, "gentle"),
                                ("vis→β×0.5", 0.5, false, "gentle"),
                                ("vis→β×0.7", 0.7, false, "gentle"),
                                ("vis→β適応", 0.0, false, "adapt_f"),
                                ("vis→履歴置換", 0.9, false, "replace"))
        r = run_policy(bf, ad, mode)
        @printf("%12s %12.4f %12.4f\n", name, r.mse, r.ghost)
        @test r.mse >= 0
    end

    # (a, b) グリッド: 合成目的 = MSE + 0.01 × 最大誤差
    @printf("\n%8s %6s %12s %12s %12s\n", "a", "b", "MSE", "最大誤差", "合成")
    for aa in (0.5, 0.6, 0.7), bb in (1.0, 2.0, 4.0)
        adapt_params[] = (aa, bb)
        r = run_policy(0.0, false, "adapt_f")
        @printf("%8.1f %6.1f %12.4f %12.4f %12.4f\n", aa, bb, r.mse, r.ghost,
                r.mse + 0.01 * r.ghost)
        @test r.mse >= 0
    end
end

# 空間-時間の最適配分: 時間履歴が h_max で頭打ちのとき残りを空間で埋める
@testset "空間-時間の最適配分" begin
    V = 1.0
    N = 10
    for hmax in (2, 4), b in (0.02, 1.0)
        mse_t = V / hmax
        mse_split = V / N + ((N - hmax) * b / N)^2
        bcrit = sqrt(max(mse_t - V / N, 0.0)) * N / (N - hmax)
        @printf("h_max=%d b=%.2f: 純時間 %.4f, 併用 %.4f, 臨界 b = %.3f\n", hmax, b,
                mse_t, mse_split, bcrit)
        @test (b < bcrit) == (mse_split < mse_t)
    end
end

# 差分比推定の再評価: 履歴が現在と標本を共有する (C 大) 設定
@testset "差分比推定 (C 大)" begin
    rng = Xoshiro(12)
    n = 100_000
    K = randn(rng, n)
    for m in (2, 4)
        H = [mean(@view K[max(1, t - m + 1):t]) for t in 1:n]
        lo = 101
        Kw = K[lo:end]
        Hw = H[lo:end]
        VK = var(Kw)
        VH = var(Hw)
        C = cov(Kw, Hw)
        b = mean(Hw) - mean(Kw)
        den = VK + VH - 2C + b^2
        bfull = den > 1e-12 ? clamp((VK - C) / den, 0.0, 1.0) : 0.5
        bmarg = clamp(VK / (VK + VH), 0.0, 1.0)
        Dw = Kw .- Hw
        bdiff = clamp(sum(Kw .* Dw) / max(sum(Dw .^ 2), 1e-30), 0.0, 1.0)
        mu = mean(K)
        mse(bb) = mean(((1 - bb) .* Kw .+ bb .* Hw .- mu) .^ 2)
        @printf("m=%d: 周辺 β=%.3f (MSE %.3e), 完全式 β=%.3f (MSE %.3e), 差分比 β=%.3f (MSE %.3e)\n",
                m, bmarg, mse(bmarg), bfull, mse(bfull), bdiff, mse(bdiff))
        @test mse(bdiff) <= mse(bmarg) + 1e-12
    end
end
