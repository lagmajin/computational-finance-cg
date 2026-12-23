# 実レンダラでの容量-精度: 一括 (容量 1) vs 成分別 (容量 L+1)
#
# 前段 (開口 0.12) のレベル別履歴を保存できると仮定し、
# 現段 (開口 0.16) の値への補正を比較する。
#
#   julia --startup-file=no experiments/capacity_test.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    L = 15
    n = 3_000
    np = 10_000
    scenes = [GlassScene(; hole_radius = r) for r in (0.12, 0.16)]
    rng = Xoshiro(4)

    mu = zeros(2, L + 1)
    for (i, sc) in enumerate(scenes)
        for _ in 1:np
            mu[i, :] .+= glass_path_values(sc, rng, :hole, 0.0, L)
        end
    end
    mu ./= np
    gb = [mu[2, b + 1] / mu[1, b + 1] for b in 0:L]
    gbar = sum(mu[2, :]) / sum(mu[1, :])
    target = sum(mu[2, :])

    est_l = zeros(n, L + 1)
    K_l = zeros(n, L + 1)
    for r in 1:n
        est_l[r, :] = glass_path_values(scenes[1], rng, :hole, 0.0, L)
        v1 = glass_path_values(scenes[2], rng, :hole, 0.0, L)
        v2 = glass_path_values(scenes[2], rng, :hole, 0.0, L)
        K_l[r, :] .= (v1 .+ v2) ./ 2
    end
    Hb = [sum(est_l[r, :]) * gbar for r in 1:n]
    Hc = [sum(est_l[r, b + 1] * gb[b + 1] for b in 0:L) for r in 1:n]
    Ktot = vec(sum(K_l; dims = 2))

    @printf("target = %.5f\n", target)
    for (name, Hh) in (("一括 (容量 1)", Hb), ("成分別 (容量 L+1)", Hc))
        VK = var(Ktot)
        VH = var(Hh)
        C = cov(Ktot, Hh)
        b = mean(Hh) - mean(Ktot)
        den = VK + VH - 2C + b^2
        beta = den > 1e-12 ? clamp((VK - C) / den, 0.0, 1.0) : 0.5
        mse = mean(((1 - beta) .* Ktot .+ beta .* Hh .- target) .^ 2)
        @printf("%-20s β=%.3f MSE=%.3e\n", name, beta, mse)
    end
end

main()
