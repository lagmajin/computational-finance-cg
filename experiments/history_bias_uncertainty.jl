# Replay previous held-out runs and estimate sampling error for the 25% threshold.
# julia --project=. experiments/history_bias_uncertainty.jl
include("history_bias_holdout.jl")

function uncertainty_trial(x, seed; n=100_000, nref=1_000_000)
    base = GlassScene(; center=(0.2,0.3,0.2))
    pilot = paths(base,x,n,seed)
    test = paths(base,x,n,seed+1)
    rng = Xoshiro(seed+2)
    refs = [sample_at(base,x,rand(rng,UInt64)) for _ in 1:nref]
    mu = mean(refs)
    model = pick_model(view(pilot,1:div(n,2),:), view(pilot,div(n,2)+1:n,:), 2.0)
    y = model.nt == -1 ? view(test,:,1) : columns(test,model.nt,2.0)*model.w
    ymean = mean(y)
    diff = ymean-mu
    # Account for the shared reference in the signed threshold difference.
    factor = diff >= 0 ? 1.25 : 0.75
    margin = abs(diff)-0.25*mu
    se = sqrt(var(y)/n + factor^2*var(refs)/nref)
    @printf("x=%.1f seed=%d nt=%d mean=%.9g ref=%.9g bias=%.9g margin=%.9g se=%.9g\n", x,seed,model.nt,ymean,mu,diff,margin,se)
end
for x in (0.6,0.8), seed in 9101:100:10001
    uncertainty_trial(x,seed)
end
