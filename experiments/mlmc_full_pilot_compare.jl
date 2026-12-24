# Full finite-level MLMC with experimental zero-hit variance upper bound.
# Production uses common random-number prefixes, independent of the pilot.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_full_pilot_compare.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function allocation(V,C,eps)
    S=sum(sqrt.(V.*C))
    [max(1,ceil(Int,2/eps^2*sqrt(V[i]/C[i])*S)) for i in eachindex(V)]
end

function trial(scene,L,eps,pilot,id)
    C=Float64.(1:L+1); v=zeros(L+1); vupper=zeros(L+1); zero_count=0
    pu=-expm1(log(0.05)/pilot)
    for l in 0:L
        rng=Xoshiro(6000000+id*100+l)
        k=sum(!iszero(delta_sample(scene,rng,l)) for _ in 1:pilot)
        p=k/pilot; w=scene.albedo^(l+1)*scene.env
        v[l+1]=w^2*p*(1-p)*pilot/(pilot-1)
        vupper[l+1]=k==0 ? w^2*pu*(1-pu) : v[l+1]
        zero_count+=k==0
    end
    M0=allocation(v,C,eps); M1=allocation(vupper,C,eps)
    est0=0.0; est1=0.0
    for l in 0:L
        rng=Xoshiro(7000000+id*100+l)
        sum0=0.0; sum1=0.0
        for k in 1:max(M0[l+1],M1[l+1])
            value=delta_sample(scene,rng,l)
            k<=M0[l+1] && (sum0+=value)
            k<=M1[l+1] && (sum1+=value)
        end
        est0+=sum0/M0[l+1]; est1+=sum1/M1[l+1]
    end
    pilotcost=pilot*sum(C)
    return (est0,est1,sqrt(sum(v./M0)),sqrt(sum(vupper./M1)),
            pilotcost+sum(M0.*C),pilotcost+sum(M1.*C),zero_count,sum(M0),sum(M1))
end

function main()
    scene=BoxScene(albedo=0.9,env=1.0);L=40;eps=0.005;pilot=2000
    reps=isempty(ARGS) ? 200 : parse(Int,only(ARGS))
    rng=Xoshiro(5900000); nref=2_000_000
    ref,vr=level_stats(() -> plain_sample(scene,rng,L),nref)
    refse=sqrt(vr/nref)
    @printf("reference L=%d n=%d mean=%.9g se=%.9g target=%.9g reps=%d\n",L,nref,ref,refse,eps/sqrt(2),reps)
    rows=Matrix{Float64}(undef,reps,9)
    for i in 1:reps
        rows[i,:].=trial(scene,L,eps,pilot,i)
    end
    for (name,e,n,c,m) in (("plugin",1,3,5,8),("zero_upper",2,4,6,9))
        err=rows[:,e].-ref
        @printf("%s rmse=%.9g sd=%.9g mean_error=%.9g nominal=%.9g cost=%.9g prod_samples=%.9g abs_err_gt_2nom=%d\n",name,sqrt(mean(abs2,err)),std(rows[:,e]),mean(err),mean(rows[:,n]),mean(rows[:,c]),mean(rows[:,m]),count(abs.(err).>2 .* rows[:,n]))
    end
    sqdiff=(rows[:,2].-ref).^2 .- (rows[:,1].-ref).^2
    @printf("paired_squared_error_diff mean=%.9g se=%.9g\n",mean(sqdiff),std(sqdiff)/sqrt(reps))
    @printf("pilot_zero_levels mean=%.6g min=%.0f max=%.0f\n",mean(rows[:,7]),minimum(rows[:,7]),maximum(rows[:,7]))
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
