# Compare allocation at three camera positions with paired seeds.
# julia --project=. experiments/history_position_sweep.jl
include("history_step_budget.jl")

function trial(x, seed; n=100_000, nref=1_000_000)
    base = GlassScene(; center=(0.2, 0.3, 0.2))
    train = paths(base, x, n, seed)
    test = paths(base, x, n, seed+1)
    rng = Xoshiro(seed+2)
    mu = mean(sample_at(base, x, rand(rng, UInt64)) for _ in 1:nref)
    target = mean(view(train, :, 1))
    for gain in (1.0, 2.0)
        models = map(0:5) do nt
            a = columns(train, nt, gain)
            w = fit(a, target)
            (w=w, risk=mean(abs2, a*w .- target))
        end
        choice = argmin([m.risk for m in models])
        losses = [mean(abs2, columns(test, nt, gain)*models[nt+1].w .- mu) for nt in 0:5]
        @assert all(isfinite, losses)
        @printf("x=%.1f seed=%d gain=%.1f selected=%d chosen=%.9g fixed0=%.9g fixed5=%.9g oracle=%.9g reference=%.9g\n", x, seed, gain, choice-1, losses[choice], losses[1], losses[6], minimum(losses), mu)
    end
end

for x in (0.4, 0.6, 0.8), seed in 7101:100:8001
    trial(x, seed)
end

# Inspect the bias of the spatial estimator in one illustrative trial.
let base = GlassScene(; center=(0.2, 0.3, 0.2)), x = 0.8
    train = paths(base, x, 100_000, 7101)
    test = paths(base, x, 100_000, 7102)
    for nt in (0, 5)
        a = columns(train, nt, 1.0)
        weights = fit(a, mean(view(train, :, 1)))
        @printf("diagnostic nt=%d weights=%s test_mean=%.9g\n", nt,
                repr(weights), mean(columns(test, nt, 1.0)*weights))
    end
end
