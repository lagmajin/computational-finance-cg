# Confirm k=1 vs k=2 on new seeds at x=0.8, gain=2.
# julia --project=. experiments/history_guard_confirm.jl
include("history_bias_guard.jl")
function confirm(seed; n=100_000,nref=1_000_000)
    x=0.8; gain=2.0
    base=GlassScene(;center=(0.2,0.3,0.2))
    pilot=paths(base,x,n,seed)
    test=paths(base,x,n,seed+1)
    rng=Xoshiro(seed+2)
    ref=mean(sample_at(base,x,rand(rng,UInt64)) for _ in 1:nref)
    fitdata=view(pilot,1:50_000,:); checkdata=view(pilot,50_001:100_000,:)
    for k in (1.0,2.0)
        m=cautious_model(fitdata,checkdata,gain;k=k)
        y=m.nt == -1 ? view(test,:,1) : columns(test,m.nt,gain)*m.w
        @printf("seed=%d k=%.1f nt=%d ref=%.9g bias=%.9g mse=%.9g\n",seed,k,m.nt,ref,mean(y)-ref,mean(abs2,y .- ref))
    end
end
for seed in 12101:100:14001
    confirm(seed)
end
