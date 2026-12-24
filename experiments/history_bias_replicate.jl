# Independently reevaluate the five models that exceeded 25% after extension.
# julia --project=. experiments/history_bias_replicate.jl
include("history_bias_holdout.jl")

function replicate(x,seed; pilot_n=100_000, test_n=1_000_000, ref_n=5_000_000)
    base=GlassScene(;center=(0.2,0.3,0.2))
    pilot=paths(base,x,pilot_n,seed)
    model=pick_model(view(pilot,1:50_000,:),view(pilot,50_001:100_000,:),2.0)
    test=paths(base,x,test_n,seed+20_000)
    rng=Xoshiro(seed+40_000)
    refs=[sample_at(base,x,rand(rng,UInt64)) for _ in 1:ref_n]
    y=model.nt == -1 ? view(test,:,1) : columns(test,model.nt,2.0)*model.w
    mu=mean(refs); diff=mean(y)-mu
    factor=diff>=0 ? 1.25 : 0.75
    margin=abs(diff)-0.25*mu
    se=sqrt(var(y)/test_n+factor^2*var(refs)/ref_n)
    @printf("x=%.1f seed=%d nt=%d reference=%.9g bias=%.9g margin=%.9g se=%.9g\n",x,seed,model.nt,mu,diff,margin,se)
end
for (x,seed) in ((0.6,9501),(0.6,9801),(0.8,9201),(0.8,9701),(0.8,10001))
    replicate(x,seed)
end
