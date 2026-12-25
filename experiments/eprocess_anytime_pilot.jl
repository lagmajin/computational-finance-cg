# julia --startup-file=no experiments/eprocess_anytime_pilot.jl
# e-process / test martingale（anytime-valid evidence）の exact core。
# 金融の Kelly betting / log-growth（kelly_ce_kl_optimum.jl）と同じ「対数成長」だが、
# ここでは仮説検定の証拠として使う: 帰無 p0 の下で E[e_n]=1 を保つ betting score は
# 任意停止（逐次のぞき見・pilot を見ながら打ち切る）でも安全。
# selection_bias_fdr.jl の「のぞき見/多重選択で偽陽性が膨らむ」問題に対し、
# e-value は Ville の不等式で P(sup_n e_n >= 1/α) <= α を与える（anytime-valid）。
# sprt_sequential_pilot.jl の固定 α,β SPRT を補完し、optional stopping でも破綻しない証拠を与える。
using Test, Printf

# Bernoulli(p) の 1 ステップ e-value（betting score）: 観測 X∈{0,1} に対し
# e(X) = q(X)/p0(X)。q は代替の賭け分布（p0!=q なら power、p0 と同じなら無情報）。
function e_step(x::Int, p0, q)
    @assert x == 0 || x == 1
    return x == 1 ? q / p0 : (1 - q) / (1 - p0)
end

# パス全体の e-process（積）。独立同分布なら積は非負マルチンゲール。
function e_process(xs, p0, q)
    e = 1.0
    path = Float64[e]
    for x in xs
        e *= e_step(x, p0, q)
        push!(path, e)
    end
    return path # length = n+1, path[1]=1
end

# すべての長さ n の Bernoulli パスを列挙して E_{p0}[f(path)] を厳密計算。
function expectation_under_p0(f, n, p0)
    s = 0.0
    for mask in 0:(2^n - 1)
        xs = [(mask >> (n - i)) & 1 for i in 1:n] # MSB first
        prob = prod(x == 1 ? p0 : (1 - p0) for x in xs)
        s += prob * f(xs)
    end
    return s
end

# ある閾値を「いつか跨ぐ」確率（anytime rejection）をパス列挙で厳密計算。
function prob_ever_cross(n, p0, q, threshold)
    s = 0.0
    for mask in 0:(2^n - 1)
        xs = [(mask >> (n - i)) & 1 for i in 1:n]
        prob = prod(x == 1 ? p0 : (1 - p0) for x in xs)
        path = e_process(xs, p0, q)
        if any(path .>= threshold)
            s += prob
        end
    end
    return s
end

# 固定時刻 n のみで棄却する確率。
function prob_cross_at_end(n, p0, q, threshold)
    s = 0.0
    for mask in 0:(2^n - 1)
        xs = [(mask >> (n - i)) & 1 for i in 1:n]
        prob = prod(x == 1 ? p0 : (1 - p0) for x in xs)
        e = e_process(xs, p0, q)[end]
        if e >= threshold
            s += prob
        end
    end
    return s
end

@testset "e-process anytime-valid pilot evidence" begin
    # 深いレベルの帰無 p0=0.01（inactive）に対し、active を疑う賭け q=0.05。
    p0 = 0.01
    q = 0.05
    alpha = 0.05
    thr = 1 / alpha

    # 1) 1ステップの平均が 1（公正な betting score）: E_{p0}[q(X)/p0(X)] = 1。
    e1 = p0 * e_step(1, p0, q) + (1 - p0) * e_step(0, p0, q)
    @test isapprox(e1, 1.0; atol=1e-12)

    # 2) 任意の固定 n で E_{p0}[e_n] = 1（test martingale）。
    for n in 1:8
        En = expectation_under_p0(xs -> e_process(xs, p0, q)[end], n, p0)
        @test isapprox(En, 1.0; atol=1e-10)
    end

    # 3) Ville の不等式: P_{p0}(sup_{k<=n} e_k >= 1/α) <= α。
    #    固定時刻の Markov も P(e_n >= 1/α) <= α だが、anytime は sup を取るので緩い側。
    for n in 1:10
        p_any = prob_ever_cross(n, p0, q, thr)
        p_end = prob_cross_at_end(n, p0, q, thr)
        @test p_any <= alpha + 1e-9    # Ville: anytime-valid
        @test p_end <= alpha + 1e-9    # Markov: fixed-time
        @test p_end <= p_any + 1e-9    # sup は fixed-time より棄却しやすい
    end

    # 4) optional stopping の安全性: 途中で「良いところ取り」しても type-I は α 以下。
    #    停止則: 最初に e_k >= thr になったら止める（なければ n まで見る）。棄却率は <=α。
    function prob_stopped_reject(n, p0, q, threshold)
        s = 0.0
        for mask in 0:(2^n - 1)
            xs = [(mask >> (n - i)) & 1 for i in 1:n]
            prob = prod(x == 1 ? p0 : (1 - p0) for x in xs)
            path = e_process(xs, p0, q)
            # optional stop at first crossing
            idx = findfirst(v -> v >= threshold, path)
            if idx !== nothing
                s += prob
            end
        end
        return s
    end
    for n in 1:10
        @test prob_stopped_reject(n, p0, q, thr) <= alpha + 1e-9
        # 停止則での棄却率は sup_ever_cross と同じ（最初の到達で判定するため）
        @test isapprox(prob_stopped_reject(n, p0, q, thr), prob_ever_cross(n, p0, q, thr); atol=1e-12)
    end

    # 5) power（代替 p1=0.05 が真のとき）: evidence は伸びる。
    #    E_{p1}[log e_step] > 0（対数成長率）。固定時刻の E_{p1}[e_n] = (E_{p1}[e_step])^n は指数成長。
    p1 = 0.05
    eg = p1 * log(e_step(1, p0, q)) + (1 - p1) * log(e_step(0, p0, q))
    @test eg > 0
    mean_e1_under_p1 = p1 * e_step(1, p0, q) + (1 - p1) * e_step(0, p0, q)
    @test mean_e1_under_p1 > 1.0
    for n in (10, 30, 60)
        @test mean_e1_under_p1^n > 1.0
    end
    # 小さい n では代替下の anytime 棄却確率も上がる（厳密列挙で確認）
    p_any_alt_10 = 0.0
    for mask in 0:(2^10 - 1)
        xs = [(mask >> (10 - i)) & 1 for i in 1:10]
        prob = prod(x == 1 ? p1 : (1 - p1) for x in xs)
        path = e_process(xs, p0, q)
        if any(path .>= thr)
            p_any_alt_10 += prob
        end
    end
    @test p_any_alt_10 > prob_ever_cross(10, p0, q, thr) # 代替の方が検出しやすい

    # 6) 誤った賭け（q が p0 と逆方向）でも帰無下の type-I 安全性は壊れない（power が落ちるだけ）。
    q_bad = 0.001
    e1_bad = p0 * e_step(1, p0, q_bad) + (1 - p0) * e_step(0, p0, q_bad)
    @test isapprox(e1_bad, 1.0; atol=1e-12)
    @test prob_ever_cross(10, p0, q_bad, thr) <= alpha + 1e-9

    @printf("e-process p0=%.2f q=%.2f alpha=%.2f: E_p0[e1]=%.1f E_p0[e_8]=%.6f; Ville sup-cross(n<=10)=%.6f <= %.2f (fixed-end=%.6f); E_p1[log e_step]=%.4f; bad-q still E_p0[e1]=%.1f sup-cross=%.6f\n",
            p0, q, alpha, e1,
            expectation_under_p0(xs -> e_process(xs, p0, q)[end], 8, p0),
            prob_ever_cross(10, p0, q, thr), alpha, prob_cross_at_end(10, p0, q, thr),
            eg, e1_bad, prob_ever_cross(10, p0, q_bad, thr))
end
