# 分散推定の安定化: 周辺標本分散 vs median-of-means (MoM) と、MoM のバッチ数 K の掃引
#
#   julia --project=. experiments/variance_robustness.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = GlassScene(; albedo = 0.9)
    l = 8
    n = 100_000
    highs = [1.0 * 0.9^b for b in 0:(l - 1)]
    variants = [
        ("固定      ", r -> glass_delta_window(scene, r, :hole, 0.5, l)),
        ("hi スケール", r -> glass_delta_window(scene, r, :hole, 0.5, l; hi = highs)),
    ]

    # 各変種・各シードのサンプル列を集める (トレースはここだけ)
    samples = Dict{String, Vector{Vector{Float64}}}()
    for (name, f) in variants
        samples[name] = Vector{Vector{Float64}}()
        for seed in (1, 2, 3)
            rng = Xoshiro(seed)
            vals = Vector{Float64}(undef, n)
            for i in 1:n
                vals[i], _ = f(rng)
            end
            push!(samples[name], vals)
        end
    end

    # 周辺分散 (裾に弱い) / MoM / Hill (クリップ + 尾補正, ブートストラップ se)
    @printf("\n%-12s %4s %12s %12s %14s\n", "変種", "seed", "周辺", "MoM", "Hill ± se")
    for (name, _) in variants
        for (k, vals) in enumerate(samples[name])
            marg = var(vals)
            mo = mom_variance(vals)[1]
            hi, se = hill_moment(vals; B = 100)
            hi -= (sum(vals) / length(vals))^2
            @printf("%-12s %4d %12.3e %12.3e %10.3e ± %.1e\n", name, k, marg, mo,
                    hi, se)
        end
    end

    # Hill のクリップ閾値の感度 (固定窓・hi スケール窓, seed 1)
    @printf("\nHill 閾値の感度 (seed 1):\n%8s %14s %14s %10s\n", "tau_q",
            "固定", "hi スケール", "比")
    for tq in (0.9, 0.95, 0.99, 0.995, 0.999)
        hs = Float64[]
        for name in ("固定      ", "hi スケール")
            vals = samples[name][1]
            h, se = hill_moment(vals; tau_q = tq, B = 100)
            push!(hs, h - (sum(vals) / length(vals))^2)
        end
        @printf("%8.3f %14.3e %14.3e %10.2f\n", tq, hs[1], hs[2], hs[2] / hs[1])
    end

    # MoM のバッチ数 K の掃引 (固定窓)
    @printf("\nK の掃引 (固定窓):\n%6s %12s %12s %12s %12s\n", "K", "MoM seed1",
            "seed2", "seed3", "se 平均")
    for K in (10, 30, 100, 300, 1000)
        row = Float64[]
        ses = Float64[]
        for vals in samples["固定      "]
            v, se = mom_variance(vals; K = K)
            push!(row, v)
            push!(ses, se)
        end
        @printf("%6d %12.3e %12.3e %12.3e %12.2e\n", K, row[1], row[2], row[3],
                sum(ses) / 3)
    end
end

main()
