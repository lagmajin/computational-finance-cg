# Extend the seven previously observed threshold exceedances, reusing prefixes.
# julia --project=. experiments/history_bias_extend.jl
include("history_bias_holdout.jl")

function trial(x,seed; pilot_n=100_000, test_n=1_000_000, ref_n=5_000_000)
    base=GlassScene(;center=(0.2,0.3,0.2))
    pilot=paths(base,x,pilot_n,seed)
    model=pick_model(view(pilot,1:50_000,:),view(pilot,50_001:100_000,:),2.0)
    test=paths(base,x,test_n,seed+1)
    rng=Xoshiro(seed+2)
    refs=[sample_at(base,x,rand(rng,UInt64)) for _ in 1:ref_n]
    y=model.nt == -1 ? view(test,:,1) : columns(test,model.nt,2.0)*model.w
    for (n,nref) in ((100_000,1_000_000),(test_n,ref_n))
        ys=view(y,1:n); rs=view(refs,1:nref)
        mu=mean(rs); diff=mean(ys)-mu
        factor=diff>=0 ? 1.25 : 0.75
        margin=abs(diff)-0.25*mu
        se=sqrt(var(ys)/n+factor^2*var(rs)/nref)
        @printf("x=%.1f seed=%d nt=%d testn=%d refn=%d reference=%.9g bias=%.9g margin=%.9g se=%.9g\n",x,seed,model.nt,n,nref,mu,diff,margin,se)
    end
end
for (x,seed) in ((0.6,9201),(0.6,9501),(0.6,9801),(0.6,9901),
                 (0.8,9201),(0.8,9701),(0.8,10001))
    trial(x,seed)
end
