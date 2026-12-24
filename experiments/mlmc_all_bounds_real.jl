# Real BoxScene MLMC comparison using simultaneous fixed-n binomial upper bounds.
# Generate data/mlmc_cp_upper.csv with experiments/mlmc_cp_table.py first.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_all_bounds_real.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("mlmc_full_pilot_compare.jl")

function read_upper(path,pilot)
    lines=readlines(path);@assert first(lines)=="k,upper" && length(lines)==pilot+2
    u=zeros(pilot+1)
    for k in 0:pilot
        fields=split(lines[k+2],','); @assert parse(Int,fields[1])==k
        u[k+1]=parse(Float64,fields[2])
    end
    @assert all(isfinite,u) && all(0 .<= u .<= 1) && issorted(u) && u[end]==1
    @assert isapprox(u[1],-expm1(log(0.05/41)/pilot),rtol=1e-11)
    return u
end

function real_trial(scene,L,eps,pilot,id,u)
    C=Float64.(1:L+1);v=zeros(L+1);vzero=zeros(L+1);vall=zeros(L+1);zeros_count=0
    for l in 0:L
        rng=Xoshiro(6000000+id*100+l)
        k=sum(!iszero(delta_sample(scene,rng,l)) for _ in 1:pilot)
        p=k/pilot;w=scene.albedo^(l+1)*scene.env
        v[l+1]=w^2*p*(1-p)*pilot/(pilot-1)
        q=min(u[k+1],0.5);vall[l+1]=w^2*q*(1-q)
        vzero[l+1]=k==0 ? vall[l+1] : v[l+1]
        zeros_count+=k==0
    end
    Vs=(v,vzero,vall); Ms=[allocation(V,C,eps) for V in Vs]
    est=zeros(3)
    for l in 0:L
        rng=Xoshiro(7000000+id*100+l); totals=zeros(3)
        for k in 1:maximum(M[l+1] for M in Ms)
            value=delta_sample(scene,rng,l)
            for i in 1:3
                k<=Ms[i][l+1] && (totals[i]+=value)
            end
        end
        for i in 1:3
            est[i]+=totals[i]/Ms[i][l+1]
        end
    end
    out=zeros(3,4)
    for i in 1:3
        out[i,:].=(est[i],sqrt(sum(Vs[i]./Ms[i])),pilot*sum(C)+sum(Ms[i].*C),sum(Ms[i]))
    end
    @assert out[3,2]<=eps/sqrt(2)*(1+1e-12)
    return out,zeros_count
end

function all_bounds_main()
    scene=BoxScene(albedo=0.99,env=1.0);L=40;eps=0.005;pilot=2000
    reps=isempty(ARGS) ? 128 : parse(Int,only(ARGS));@assert reps>=2
    u=read_upper("data/mlmc_cp_upper.csv",pilot)
    rng=Xoshiro(15900000);nref=2_000_000
    ref,vr=level_stats(() -> plain_sample(scene,rng,L),nref);refse=sqrt(vr/nref)
    values=zeros(reps,3,4);zero_counts=zeros(reps)
    for i in 1:reps
        values[i,:,:],zero_counts[i]=real_trial(scene,L,eps,pilot,400+i,u)
    end
    @printf("ref=%.9g ref_se=%.9g target=%.9g reps=%d\n",ref,refse,eps/sqrt(2),reps)
    for (i,name) in enumerate(("plugin","zero_family","all_family"))
        err=values[:,i,1].-ref
        @printf("%s rmse=%.9g sd=%.9g nominal=%.9g cost=%.9g samples=%.9g outlier_0.05=%d err_gt_target=%d err_gt_2nom=%d max_abs=%.9g\n",name,sqrt(mean(abs2,err)),std(values[:,i,1]),mean(values[:,i,2]),mean(values[:,i,3]),mean(values[:,i,4]),count(abs.(err).>0.05),count(abs.(err).>eps/sqrt(2)),count(abs.(err).>2 .* values[:,i,2]),maximum(abs.(err)))
    end
    for i in (2,3)
        diff=(values[:,i,1].-ref).^2 .- (values[:,1,1].-ref).^2
        @printf("paired_%d sqdiff=%.9g se=%.9g\n",i,mean(diff),std(diff)/sqrt(reps))
    end
    @printf("pilot_zero_levels mean=%.9g min=%.0f max=%.0f\n",mean(zero_counts),minimum(zero_counts),maximum(zero_counts))
end
all_bounds_main()
