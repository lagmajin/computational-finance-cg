# julia --project=. experiments/history_step_budget.jl
# Compare the same five extra samples as spatial_temporal.jl:sweep3.
# Each row is an independent realization of the first frame after a gain step.
using ComputationalFinanceCG, Random, Statistics, LinearAlgebra, Printf

function sample_at(base, x, seed)
    scene = GlassScene(base.albedo, base.env, (x, 0.0, 0.9), (0.0, 0.0, -1.0),
                       base.center, base.radius, base.ior, base.hole_radius)
    caustic_sample(scene, Xoshiro(seed), :hole, 0.5)[1]
end

function paths(base, x, n, seed)
    rng = Xoshiro(seed)
    values = Matrix{Float64}(undef, n, 11)
    for i in 1:n
        common = rand(rng, UInt64)
        for j in 0:5
            values[i, j+1] = sample_at(base, x + 0.05*j, common)
        end
        for j in 7:11
            values[i, j] = sample_at(base, x, rand(rng, UInt64))
        end
    end
    values
end

function columns(v, nt, gain)
    spatial = v[:, 1:6-nt]
    nt == 0 && return spatial
    hcat(spatial, gain .* mean(view(v, :, 7:6+nt), dims=2))
end

# Eliminate the first coefficient using sum(w)=1. This handles dependent
# columns without assuming a nonsingular covariance matrix.
function fit(x, target)
    a = x .- target
    d = a[:, 2:end] .- a[:, 1]
    tail = -pinv(d' * d) * (d' * a[:, 1])
    [1-sum(tail); tail]
end

# Spend exactly five extra samples. Choose the split on training data only.
function fixed_budget(train, test, mu, gain)
    target = mean(view(train, :, 1))
    candidates = map(0:5) do nt
        a = columns(train, nt, gain)
        w = fit(a, target)
        @assert size(a, 2) == 1 + (5 - nt) + (nt > 0)
        @assert isapprox(sum(w), 1)
        (risk=mean(abs2, a * w .- target), weights=w)
    end
    idx = argmin([c.risk for c in candidates])
    losses = map(0:5) do nt
        y = columns(test, nt, gain) * candidates[nt + 1].weights
        mean(abs2, y .- mu)
    end
    @assert all(isfinite, losses)
    @printf("budget=5 gain=%.2f selected=%d MSE[0:5]", gain, idx - 1)
    for loss in losses
        @printf(" %.8g", loss)
    end
    println()
end

function experiment(n, seed; x=0.6)
    base = GlassScene(; center=(0.2, 0.3, 0.2))
    train = paths(base, x, n, seed)
    test = paths(base, x, n, seed+1)
    rng = Xoshiro(seed+2)
    mu = mean(sample_at(base, x, rand(rng, UInt64)) for _ in 1:10n)
    @printf("seed=%d n=%d reference=%.8g fresh=%.8g\n", seed, n, mu, mean(abs2, test[:, 1] .- mu))
    normalized = Dict{Int,Float64}()
    ecs = Dict{Tuple{Float64,Int},Float64}()
    ec_vecs = Dict{Tuple{Float64,Int},Vector{Float64}}()
    bstars = Dict{Float64,Float64}()
    for gain in (1.0, 0.75, 0.5, 0.25, 2.0), nt in (0, 2, 5)
        a = columns(train, nt, gain)
        b = columns(test, nt, gain)
        wc = fit(a, mean(a, dims=1))
        # Training estimate only. No access to test paths or reference.
        wr = fit(a, mean(a[:, 1]))
        @assert isapprox(sum(wc), 1) && isapprox(sum(wr), 1)
        ec = b * wc .- mu
        ecs[(gain, nt)] = mean(abs2, ec)
        ec_vecs[(gain, nt)] = ec
        if nt == 5
            xsp = a[:, 1]
            xt = a[:, end]
            vK = var(xsp)
            vH = var(xt)
            Cc = cov(xsp, xt)
            bb = mean(xt) - mean(xsp)
            den = vK + vH - 2 * Cc + bb^2
            bstars[gain] = den > 1e-12 ? clamp((vK - Cc) / den, 0.0, 1.0) : 0.5
        end
        er = b * wr .- mu
        # With known nonzero gain and no other changes, dividing the old
        # paths by gain recovers the same inputs as the unit-gain trial.
        if gain == 1
            normalized[nt] = mean(abs2, ec)
        end
        @printf("%.2f %d %.8g %.8g %.8g %.8g %.8g\n", gain, nt,
                mean(abs2, ec), mean(abs2, er), mean(ec), mean(er), normalized[nt])
    end
    # Issue #10 の提案: β* (バイアス項込み) で時間優先を切り替える
    @printf("規則: β* で nt を選択\n")
    for gain in sort(collect(keys(bstars)))
        nt = bstars[gain] > 0.05 ? 5 : 0
        @printf("  gain=%.2f β*=%.3f → nt=%d: MSE=%.6g (最良固定 %.6g)\n", gain,
                bstars[gain], nt, ecs[(gain, nt)],
                min(ecs[(gain, 0)], ecs[(gain, 5)]))
    end
    # Both endpoints together consume ten extra samples.
    @printf("連続 β* ブレンド (追加10本):\n")
    for gain in sort(collect(keys(bstars)))
        fixed_budget(train, test, mu, gain)
        bl = (1 - bstars[gain]) .* ec_vecs[(gain, 0)] .+
             bstars[gain] .* ec_vecs[(gain, 5)]
        @printf("  gain=%.2f β*=%.3f: ブレンド %.6g (nt=0 %.6g, nt=5 %.6g)\n", gain,
                bstars[gain], mean(abs2, bl), ecs[(gain, 0)], ecs[(gain, 5)])
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("history_gain nt cov_MSE risk_MSE cov_bias risk_bias normalized_cov_MSE")
    for seed in (length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [201, 301, 401])
        experiment(isempty(ARGS) ? 100_000 : parse(Int, ARGS[1]), seed)
    end
end
