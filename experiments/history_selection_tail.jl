# julia --project=. experiments/history_selection_tail.jl
# Diagnose whether large individual contributions coincide with allocation selection.
include("history_step_budget.jl")

function trial(seed; n=100_000, nref=1_000_000)
    base = GlassScene(; center=(0.2, 0.3, 0.2))
    train = paths(base, 0.6, n, seed)
    test = paths(base, 0.6, n, seed+1)
    rng = Xoshiro(seed+2)
    mu = mean(sample_at(base, 0.6, rand(rng, UInt64)) for _ in 1:nref)
    target = mean(view(train, :, 1))
    candidates = map(0:5) do nt
        a = columns(train, nt, 1.0)
        w = fit(a, target)
        (risk=mean(abs2, a*w .- target), w=w)
    end
    selected = argmin([c.risk for c in candidates])-1
    losses = [mean(abs2, columns(test, nt, 1.0)*candidates[nt+1].w .- mu) for nt in 0:5]
    center = view(train, :, 1)
    squares = abs2.(center .- target)
    ss = sum(squares)
    top = partialsort(squares, 1:1000; rev=true)
    @printf("seed=%d selected=%d mean=%.9g nonzero=%d max=%.9g top1pct_fraction=%.9g train0=%.9g train5=%.9g testselected=%.9g test5=%.9g\n", seed, selected, target, count(!iszero, center), maximum(center), sum(top)/ss, candidates[1].risk, candidates[6].risk, losses[selected+1], losses[6])
end

for seed in 3001:100:4901
    trial(seed)
end
