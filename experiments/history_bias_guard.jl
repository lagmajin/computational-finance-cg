# Exploratory uncertainty margin for the held-out bias gate.
# julia --project=. experiments/history_bias_guard.jl
include("history_bias_holdout.jl")

function cautious_model(fitdata, checkdata, gain; k=2.0)
    target = mean(view(fitdata,:,1))
    center = view(checkdata,:,1)
    models = map(0:5) do nt
        a = columns(fitdata,nt,gain)
        w = fit(a,target)
        y = columns(checkdata,nt,gain)*w
        upper = y .- 1.25.*center
        lower = 0.75.*center .- y
        eligible = mean(upper)+k*std(upper)/sqrt(length(upper)) <= 0 &&
                   mean(lower)+k*std(lower)/sqrt(length(lower)) <= 0
        (nt=nt,w=w,risk=mean(abs2,a*w .- target),eligible=eligible)
    end
    indices=findall(m -> m.eligible,models)
    # If no candidate passes, use one fresh center sample without extra samples.
    isempty(indices) && return (nt=-1,w=[1.0],risk=0.0,eligible=true)
    models[indices[argmin([models[j].risk for j in indices])]]
end
function guard_trial(x,seed; n=100_000,nref=1_000_000)
    base=GlassScene(;center=(0.2,0.3,0.2))
    pilot=paths(base,x,n,seed)
    test=paths(base,x,n,seed+1)
    rng=Xoshiro(seed+2)
    mu=mean(sample_at(base,x,rand(rng,UInt64)) for _ in 1:nref)
    fitdata=view(pilot,1:50_000,:); checkdata=view(pilot,50_001:100_000,:)
    for gain in (1.0,2.0), method in ("ordinary","guard")
        m=method=="ordinary" ? pick_model(fitdata,checkdata,gain) : cautious_model(fitdata,checkdata,gain)
        y=m.nt == -1 ? view(test,:,1) : columns(test,m.nt,gain)*m.w
        @printf("x=%.1f seed=%d gain=%.1f method=%s nt=%d ref=%.9g bias=%.9g mse=%.9g\n",x,seed,gain,method,m.nt,mu,mean(y)-mu,mean(abs2,y .- mu))
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    for x in (0.4,0.6,0.8), seed in 10101:100:11001
        guard_trial(x,seed)
    end
end
