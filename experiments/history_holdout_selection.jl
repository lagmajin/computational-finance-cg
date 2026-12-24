# Compare in-sample selection and a half-sample holdout, same 100k pilot rows.
# After choosing an allocation, both strategies refit using the full pilot.
include("history_step_budget.jl")

function candidate_weights(data, gain)
    target = mean(view(data, :, 1))
    map(0:5) do nt
        a = columns(data, nt, gain)
        w = fit(a, target)
        (w=w, risk=mean(abs2, a*w .- target))
    end
end

function trial(seed; n=100_000, nref=1_000_000)
    @assert iseven(n)
    base = GlassScene(; center=(0.2, 0.3, 0.2))
    train = paths(base, 0.6, n, seed)
    test = paths(base, 0.6, n, seed+1)
    rng = Xoshiro(seed+2)
    mu = mean(sample_at(base, 0.6, rand(rng, UInt64)) for _ in 1:nref)
    firsthalf = view(train, 1:div(n,2), :)
    secondhalf = view(train, (div(n,2)+1):n, :)
    for gain in (0.75, 1.0, 2.0)
        full = candidate_weights(train, gain)
        half = candidate_weights(firsthalf, gain)
        target = mean(view(firsthalf, :, 1))
        heldout = [mean(abs2, columns(secondhalf, nt, gain)*half[nt+1].w .- target) for nt in 0:5]
        choices = (argmin([c.risk for c in full]), argmin(heldout), 6, 1)
        losses = [mean(abs2, columns(test, nt, gain)*full[nt+1].w .- mu) for nt in 0:5]
        @printf("seed=%d gain=%.2f in=%d hold=%d in_mse=%.9g hold_mse=%.9g fixed5=%.9g fixed0=%.9g\n", seed, gain, choices[1]-1, choices[2]-1, (losses[j] for j in choices)...)
    end
end
for seed in 5101:100:7001
    trial(seed)
end
