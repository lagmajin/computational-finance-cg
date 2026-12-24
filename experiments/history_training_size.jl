# julia --project=. experiments/history_training_size.jl
# Nested training sets, with the same independent test set and reference.
include("history_step_budget.jl")

function run_trial(seed; ntrain=500_000, ntest=500_000, nref=5_000_000)
    ntrain >= 100_000 || error("ntrain must be at least 100000")
    base = GlassScene(; center=(0.2, 0.3, 0.2))
    train = paths(base, 0.6, ntrain, seed)
    test = paths(base, 0.6, ntest, seed + 1)
    rng = Xoshiro(seed + 2)
    mu = mean(sample_at(base, 0.6, rand(rng, UInt64)) for _ in 1:nref)
    for n in (100_000, ntrain), gain in (0.75, 1.0, 2.0)
        subset = view(train, 1:n, :)
        target = mean(view(subset, :, 1))
        candidates = map(0:5) do nt
            a = columns(subset, nt, gain)
            w = fit(a, target)
            (risk=mean(abs2, a * w .- target), weights=w)
        end
        selected = argmin([c.risk for c in candidates]) - 1
        losses = map(0:5) do nt
            mean(abs2, columns(test, nt, gain) * candidates[nt+1].weights .- mu)
        end
        @printf("seed=%d n=%d gain=%.2f selected=%d selected_mse=%.9g fixed5_mse=%.9g fixed0_mse=%.9g\n",
                seed, n, gain, selected, losses[selected+1], losses[6], losses[1])
    end
end

for seed in (2101, 2201, 2301, 2401, 2501)
    run_trial(seed)
end
