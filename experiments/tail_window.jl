# 尾指数からの必要サンプル数予測の検証
#
# E[v²] の相対標準誤差は n^{1-2/α} で減衰する (v の尾指数 α)。
# ガラス球シーンのサンプルで α を推定し、経験的な減衰指数と比較する。
#
#   julia --project=. experiments/tail_window.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = GlassScene(; center = (0.2, 0.3, 0.2))
    rng = Xoshiro(4)
    n = 200_000
    l = 8
    v = [glass_delta(scene, rng, :hole, 0.5, l)[1] for _ in 1:n]
    w = v .^ 2

    # 尾指数 (v の正値の上位 1% で Hill)
    pos = sort(v[v .> 0])
    kk = max(3, round(Int, 0.01 * length(pos)))
    tau = pos[end - kk]
    exc = pos[(end - kk + 1):end]
    alpha = 1 / mean(log.(exc ./ tau))
    @printf("尾指数 α(v) ≈ %.2f → α(v²) ≈ %.2f\n", alpha, alpha / 2)

    m = mean(w)
    @printf("\n%10s %16s %16s\n", "n", "相対 se (実測)", "モデル予測")
    posv = v[v .> 0]
    p = length(posv) / n
    qB = mean(posv .^ 2)
    q4 = mean(posv .^ 4)
    for nn in (10_000, 25_000, 50_000, 100_000, 200_000)
        s = std(w[1:nn]) / sqrt(nn) / m
        pred = sqrt(max(q4 / qB^2 - p, 0.0) / (nn * p))
        @printf("%10d %16.4f %16.4f\n", nn, s, pred)
    end
    @printf("\n(モデル: v = B·I, I~Bern(p), B 有界 → 有効試行数 = n·p ≈ %d)\n",
            round(Int, n * p))
    @printf("形状因子 √(q4/qB² - p) = %.3f → T* の補正後 c ≈ 24 × %.2f = %.0f\n",
            sqrt(max(q4 / qB^2 - p, 0.0)), q4 / qB^2 - p,
            24 * max(q4 / qB^2 - p, 0.0))

    s1 = std(w[1:10_000]) / sqrt(10_000) / m
    s2 = std(w) / sqrt(n) / m
    slope = log(s2 / s1) / log(n / 10_000)
    @printf("\n経験的な減衰指数 = %.3f、理論 1 - 2/α = %.3f\n", slope, 1 - 2 / alpha)
    @printf("相対 se 0.1 に必要な n の目安: %.2e (経験) / %.2e (理論)\n",
            10_000 * (0.1 / s1)^(1 / slope),
            10_000 * (0.1 / s1)^(1 / (1 - 2 / alpha)))
end

main()
