# サブサンプリング法による平均の CI (Politis-Romano-Wolf) の被覆率検証
#
# ブロック平均の経験分布から √n(θ̂_s - θ̂) の分位点を使う。
# 尾のモデルを仮定しない「絶対 CI」として使えるかを既知分布で検証する。
#
#   julia --project=. experiments/subsampling_ci.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

pareto(rng, alpha) = (1 - rand(rng))^(-1 / alpha)

function coverage(gen, truth; R = 200, n = 10_000, s = 300, seed = 1)
    rng = Xoshiro(seed)
    cov_sub = 0
    cov_norm = 0
    widths = Float64[]
    for _ in 1:R
        v = [gen(rng) for _ in 1:n]
        lo, hi = subsampling_ci(v; s = s)
        push!(widths, hi - lo)
        cov_sub += lo <= truth <= hi
        m = mean(v)
        se = std(v) / sqrt(n)
        cov_norm += abs(m - truth) <= 2 * se
    end
    return (sub = cov_sub / R, norm = cov_norm / R, width = mean(widths))
end

function main()
    dists = [
        ("Pareto(3) (平均 1.5)", r -> pareto(r, 3.0), 1.5),
        ("Pareto(1.5) 分散無限 (平均 3.0)", r -> pareto(r, 1.5), 3.0),
        ("0.95 U(0,1) + 0.05 Pareto(2.5) (平均 0.5583)",
         r -> rand(r) < 0.95 ? rand(r) : pareto(r, 2.5), 0.95 * 0.5 + 0.05 * 2.5 / 1.5),
    ]
    @printf("%-42s %6s %10s %10s %10s\n", "分布", "s", "被覆率(SS)", "被覆率(正規)",
            "平均幅")
    for (name, gen, truth) in dists
        for s in (50, 100, 300, 1000)
            c = coverage(gen, truth; s = s)
            @printf("%-42s %6d %10.2f %10.2f %10.3e\n", name, s, c.sub, c.norm,
                    c.width)
        end
    end
end

main()
