# Paired finite-depth differences for the BoxScene toy path tracer.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_truncation_bias.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function experiment()
    scene=BoxScene(albedo=0.9,env=1.0); Lmax=160
    # A shared full path agrees with the existing plain sampler's truncated value.
    for seed in 1:100, L in (10,20,40,80,160)
        a=Xoshiro(seed);b=Xoshiro(seed)
        d=path_values(scene,a,Lmax)
        @assert sum(view(d,1:L+1))==plain_sample(scene,b,L)
    end
    n=5_000_000; rng=Xoshiro(9200000); levels=(10,20,40,80)
    sumv=zeros(length(levels));sumsq=zeros(length(levels));hits=zeros(Int,length(levels)); zero160=0
    for _ in 1:n
        d=path_values(scene,rng,Lmax)
        idx=findfirst(!iszero,d)
        if isnothing(idx)
            zero160+=1
            continue
        end
        value=d[idx]
        for (j,L) in enumerate(levels)
            if idx>L+1
                sumv[j]+=value;sumsq[j]+=value^2;hits[j]+=1
            end
        end
    end
    @printf("n=%d cap=%d zero_at_cap=%d deterministic_remaining_bound=%.9g\n",n,Lmax,zero160,scene.albedo^(Lmax+2)*scene.env)
    println("L hits mean_tail se_tail deterministic_tail_bound hoeffding_upper95_infinite")
    for (j,L) in enumerate(levels)
        meanval=sumv[j]/n
        variance=max((sumsq[j]-n*meanval^2)/(n-1),0.0)
        tailbound=scene.albedo^(L+2)*scene.env
        capbound=scene.albedo^(Lmax+2)*scene.env
        upper=min(tailbound,meanval+tailbound*sqrt(log(20)/(2*n))+capbound)
        se=hits[j]>0 ? sqrt(variance/n) : NaN
        @printf("%d %d %.9g %.9g %.9g %.9g\n",L,hits[j],meanval,se,tailbound,upper)
    end
end
experiment()
