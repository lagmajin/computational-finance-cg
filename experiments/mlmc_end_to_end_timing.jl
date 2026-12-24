# End-to-end CPU timing of proxy versus pilot-counted bounce costs.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_end_to_end_timing.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("mlmc_bounce_cost.jl")

function timed_trial(scene,L,eps,pilot,id,use_bounce)
    start=time_ns()
    Cproxy=Float64.(1:L+1); C=copy(Cproxy); V=zeros(L+1)
    for l in 0:L
        rng=Xoshiro(8600000+id*100+l); hits=0; hops=0
        for _ in 1:pilot
            if use_bounce
                val,b=counted_delta(scene,rng,l);hops+=b
            else
                val=delta_sample(scene,rng,l)
            end
            hits+=!iszero(val)
        end
        p=hits/pilot;w=scene.albedo^(l+1)*scene.env
        V[l+1]=w^2*p*(1-p)*pilot/(pilot-1)
        use_bounce && (C[l+1]=hops/pilot)
    end
    M=allocation(V,C,eps); est=0.0
    for l in 0:L
        rng=Xoshiro(8700000+id*100+l); total=0.0
        for _ in 1:M[l+1]
            total+=delta_sample(scene,rng,l)
        end
        est+=total/M[l+1]
    end
    seconds=(time_ns()-start)/1e9
    return (est,seconds,sum(M),sqrt(sum(V./M)))
end

function benchmark_main()
    scene=BoxScene(albedo=0.9,env=1.0); L=40;eps=0.005;pilot=2000;reps=128
    # Warm up both timed branches; compilation and reference are not timed.
    timed_trial(scene,L,0.05,100,0,false);timed_trial(scene,L,0.05,100,0,true)
    rng=Xoshiro(5900000);ref,var=level_stats(() -> plain_sample(scene,rng,L),2_000_000)
    vals=zeros(reps,2,4)
    for rep in 1:reps
        if isodd(rep)
            vals[rep,1,:].=timed_trial(scene,L,eps,pilot,rep,false)
            vals[rep,2,:].=timed_trial(scene,L,eps,pilot,rep,true)
        else
            vals[rep,2,:].=timed_trial(scene,L,eps,pilot,rep,true)
            vals[rep,1,:].=timed_trial(scene,L,eps,pilot,rep,false)
        end
    end
    @printf("reference=%.9g ref_se=%.9g reps=%d\n",ref,sqrt(var/2_000_000),reps)
    for (i,name) in ((1,"proxy"),(2,"bounce"))
        errors=vals[:,i,1].-ref;times=vals[:,i,2]
        @printf("%s rmse=%.9g sd=%.9g nominal=%.9g mean_s=%.9g median_s=%.9g min_s=%.9g max_s=%.9g samples=%.9g\n",name,sqrt(mean(abs2,errors)),std(vals[:,i,1]),mean(vals[:,i,4]),mean(times),median(times),minimum(times),maximum(times),mean(vals[:,i,3]))
    end
    diff=vals[:,2,2].-vals[:,1,2]
    sq=(vals[:,2,1].-ref).^2 .- (vals[:,1,1].-ref).^2
    @printf("paired_time_difference mean=%.9g se=%.9g median=%.9g\n",mean(diff),std(diff)/sqrt(reps),median(diff))
    @printf("paired_squared_error_diff mean=%.9g se=%.9g\n",mean(sq),std(sq)/sqrt(reps))
end
benchmark_main()
