# Explore guard strength on shared pilot and test paths.
# julia --project=. experiments/history_guard_sweep.jl
include("history_bias_guard.jl")
function trial_sweep(x,seed; n=100_000,nref=1_000_000)
    base=GlassScene(;center=(0.2,0.3,0.2))
    pilot=paths(base,x,n,seed)
    test=paths(base,x,n,seed+1)
    rng=Xoshiro(seed+2)
    ref=mean(sample_at(base,x,rand(rng,UInt64)) for _ in 1:nref)
    fitdata=view(pilot,1:50_000,:); checkdata=view(pilot,50_001:100_000,:)
    for gain in (1.0,2.0), k in (0.0,0.5,1.0,2.0)
        m=cautious_model(fitdata,checkdata,gain;k=k)
        y=m.nt == -1 ? view(test,:,1) : columns(test,m.nt,gain)*m.w
        @printf("x=%.1f seed=%d gain=%.1f k=%.1f nt=%d ref=%.9g bias=%.9g mse=%.9g\n",x,seed,gain,k,m.nt,ref,mean(y)-ref,mean(abs2,y .- ref))
    end
end
for x in (0.4,0.6,0.8), seed in 11101:100:12001
    trial_sweep(x,seed)
end
