# β* の履歴チェーンへの拡張 (Issue #3, ガラス球パストレーサ)
#
# 段階的に開口が変わる (0.08 → 0.12 → 0.16 → 0.20)。各段で
#   est_t = (1-β)·K_t + β·ḡ_t·est_{t-1}
# と更新するとき、理論最適は β*_t = V_t / (V_t + ḡ_t² W_{t-1})
# (W_{t-1} = 補正後履歴の分散)。実測の argmin と比較する。
#
#   julia --project=. experiments/history_chain.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    holes = 0.08:0.02:0.24
    nh = length(holes)
    L = 15
    npilot = 20_000
    n = 10_000
    rng = Xoshiro(4)
    scenes = [GlassScene(; hole_radius = r) for r in holes]

    mu = zeros(nh)
    for (i, sc) in enumerate(scenes)
        s = 0.0
        for _ in 1:npilot
            s += sum(glass_path_values(sc, rng, :hole, 0.0, L))
        end
        mu[i] = s / npilot
    end

    est = zeros(n)
    @printf("%4s %8s %10s %12s %11s %11s %10s\n", "段", "ḡ", "理論 β*",
            "実測 argmin", "MSE(β*)", "MSE(0)", "1/ḡ²")
    for i in 1:(nh - 1)
        g = mu[i + 1] / mu[i]
        H = zeros(n)
        K = zeros(n)
        for r in 1:n
            k1 = sum(glass_path_values(scenes[i + 1], rng, :hole, 0.0, L))
            k2 = sum(glass_path_values(scenes[i + 1], rng, :hole, 0.0, L))
            K[r] = (k1 + k2) / 2
            H[r] = est[r] * g
        end
        target = mu[i + 1]
        if i == 1
            mse0 = mean((K .- target) .^ 2)
            @printf("%4d %8.3f %10s %12s %11s %11.3e\n", i, g, "-", "-", "-", mse0)
            est .= K
            continue
        end
        VK = var(K)
        VH = var(H)
        bstar = VK / (VK + VH)
        best = (Inf, NaN)
        for beta in 0.0:0.05:0.95
            m = mean(((1 - beta) .* K .+ beta .* H .- target) .^ 2)
            m < best[1] && (best = (m, beta))
        end
        mse_bs = mean(((1 - bstar) .* K .+ bstar .* H .- target) .^ 2)
        mse0 = mean((K .- target) .^ 2)
        @printf("%4d %8.3f %10.3f %12.2f %11.3e %11.3e %10.2f\n", i, g, bstar,
                best[2], mse_bs, mse0, 1 / g^2)
        est .= (1 - bstar) .* K .+ bstar .* H
    end
end

main()
