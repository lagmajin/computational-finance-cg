# Compare cost proxy l+1 with measured traced bounces in finite-level MLMC.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_bounce_cost.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("mlmc_full_pilot_compare.jl")

# Same operations and RNG consumption as delta_sample, with a bounce counter.
function counted_delta(scene,rng,l)
    ok,x,n=ComputationalFinanceCG.trace(scene.camera,scene.dir)
    ok && return (l==0 ? scene.env : 0.0,0)
    w=1.0; used=0
    for b in 0:l
        d=ComputationalFinanceCG.cosine_hemisphere(rng,n)
        used+=1; w*=scene.albedo
        esc,x,n=ComputationalFinanceCG.trace(x,d)
        b==l && return (esc ? w*scene.env : 0.0,used)
        esc && return (0.0,used)
    end
    return (0.0,used)
end

function trial_cost(scene,L,eps,pilot,id)
    Cp=Float64.(1:L+1); Cm=zeros(L+1); V=zeros(L+1); Vu=zeros(L+1)
    pu=-expm1(log(0.05)/pilot); pilot_bounces=0
    for l in 0:L
        rng=Xoshiro(6000000+id*100+l); hits=0; hops=0
        for _ in 1:pilot
            value,used=counted_delta(scene,rng,l)
            hits+=!iszero(value); hops+=used
        end
        pilot_bounces+=hops; Cm[l+1]=hops/pilot
        p=hits/pilot; w=scene.albedo^(l+1)*scene.env
        V[l+1]=w^2*p*(1-p)*pilot/(pilot-1)
        Vu[l+1]=hits==0 ? w^2*pu*(1-pu) : V[l+1]
    end
    variances=(V,V,Vu,Vu); costs=(Cp,Cm,Cp,Cm)
    Ms=[allocation(variances[i],costs[i],eps) for i in 1:4]
    est=zeros(4); actual=fill(Float64(pilot_bounces),4)
    for l in 0:L
        rng=Xoshiro(7000000+id*100+l); sums=zeros(4)
        for k in 1:maximum(M[l+1] for M in Ms)
            value,used=counted_delta(scene,rng,l)
            for i in 1:4
                if k<=Ms[i][l+1]
                    sums[i]+=value; actual[i]+=used
                end
            end
        end
        for i in 1:4
            est[i]+=sums[i]/Ms[i][l+1]
        end
    end
    pilotproxy=pilot*sum(Cp)
    out=zeros(4,5)
    for i in 1:4
        out[i,:].=(est[i],sqrt(sum(variances[i]./Ms[i])),
                   pilotproxy+sum(Ms[i].*Cp),actual[i],sum(Ms[i]))
    end
    return out,Cm[21],Cm[41],pilot_bounces
end

function main()
    scene=BoxScene(albedo=0.9,env=1.0); L=40; eps=0.005; pilot=2000; reps=200
    # Validate value and subsequent RNG state against existing sampler.
    for l in (0,5,20,40), seed in 1:100
        a=Xoshiro(seed);b=Xoshiro(seed)
        x,count=counted_delta(scene,a,l);y=delta_sample(scene,b,l)
        @assert x==y && 1<=count<=l+1 && rand(a)==rand(b)
    end
    rng=Xoshiro(5900000); nref=2_000_000
    ref,vr=level_stats(() -> plain_sample(scene,rng,L),nref)
    println("reference=",ref," ref_se=",sqrt(vr/nref))
    values=zeros(reps,4,5); costs=zeros(reps,3)
    for rep in 1:reps
        values[rep,:,:],costs[rep,1],costs[rep,2],costs[rep,3]=trial_cost(scene,L,eps,pilot,rep)
    end
    names=("plugin_proxy","plugin_bounces","upper_proxy","upper_bounces")
    for i in 1:4
        err=values[:,i,1].-ref
        @printf("%s rmse=%.9g sd=%.9g nominal=%.9g proxy=%.9g actual_bounces=%.9g samples=%.9g\n",names[i],sqrt(mean(abs2,err)),std(values[:,i,1]),mean(values[:,i,2]),mean(values[:,i,3]),mean(values[:,i,4]),mean(values[:,i,5]))
    end
    for i in 2:4
        sq=(values[:,i,1].-ref).^2 .- (values[:,1,1].-ref).^2
        @printf("paired_%s sqdiff=%.9g se=%.9g\n",names[i],mean(sq),std(sq)/sqrt(reps))
    end
    @printf("pilot_mean_bounces level20=%.9g level40=%.9g\n",mean(costs[:,1]),mean(costs[:,2]))
    @printf("pilot_total_bounces mean=%.9g proxy=%.9g\n",mean(costs[:,3]),pilot*sum(1:L+1))
end
if abspath(PROGRAM_FILE)==@__FILE__
    main()
end
