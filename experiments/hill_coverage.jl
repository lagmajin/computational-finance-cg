# Hill 推定 (クリップ + 尾補正) の被覆率検証
#
# 真値 E[v²] が解析的に分かる合成データで、名目 95% CI (est ± 2 se) の
# 被覆率を測定し、閾値依存の過信リスクを定量化する。
#
#   julia --project=. experiments/hill_coverage.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

# 標準パレート (台 [1, ∞)): E[X²] = α/(α-2) (α > 2)
pareto(rng, alpha) = (1 - rand(rng))^(-1 / alpha)

function coverage(gen, truth; R = 100, n = 10_000, tau_q = 0.99, B = 20, seed = 1)
    rng = Xoshiro(seed)
    cover = 0
    ests = Float64[]
    for _ in 1:R
        v = [gen(rng) for _ in 1:n]
        e, se = hill_moment(v; tau_q = tau_q, B = B)
        push!(ests, e)
        cover += abs(e - truth) <= 2 * se
    end
    return (coverage = cover / R, est_mean = mean(ests), est_std = std(ests))
end

function main()
    dists = [
        ("Pareto(3) (真値 3.0)", r -> pareto(r, 3.0), 3.0),
        ("0.95 U(0,1) + 0.05 Pareto(2.5) (真値 0.5667)",
         r -> rand(r) < 0.95 ? rand(r) : pareto(r, 2.5), 0.95 / 3 + 0.05 * 2.5 / 0.5),
    ]
    @printf("%-42s %8s %12s %12s %10s\n", "分布", "tau_q", "被覆率", "推定平均",
            "推定ばらつき")
    for (name, gen, truth) in dists
        for tq in (0.95, 0.99, 0.995)
            c = coverage(gen, truth; tau_q = tq)
            @printf("%-42s %8.3f %12.2f %12.3e %10.2e\n", name, tq, c.coverage,
                    c.est_mean, c.est_std)
        end
    end
    @printf("\n被覆率 ≈ 0.95 なら CI は妥当、大きく下回れば過信。\n")
end

main()
