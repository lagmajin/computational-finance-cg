# Reproduce the extreme trial identified in mlmc_high_albedo.jl.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_high_albedo_outlier.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("mlmc_full_pilot_compare.jl")

function diagnose(id=223)
    scene=BoxScene(albedo=0.99,env=1.0);L=40;eps=0.005;pilot=2000
    C=Float64.(1:L+1); V=zeros(L+1); Vu=zeros(L+1); counts=zeros(Int,L+1)
    pu=-expm1(log(0.05)/pilot)
    for l in 0:L
        rng=Xoshiro(6000000+id*100+l)
        k=sum(!iszero(delta_sample(scene,rng,l)) for _ in 1:pilot)
        counts[l+1]=k;p=k/pilot;w=scene.albedo^(l+1)*scene.env
        V[l+1]=w^2*p*(1-p)*pilot/(pilot-1)
        Vu[l+1]=k==0 ? w^2*pu*(1-pu) : V[l+1]
    end
    M0=allocation(V,C,eps);M1=allocation(Vu,C,eps)
    est0=0.0;est1=0.0;found=0
    for l in 0:L
        rng=Xoshiro(7000000+id*100+l);sum0=0.0;sum1=0.0
        for k in 1:max(M0[l+1],M1[l+1])
            value=delta_sample(scene,rng,l)
            k<=M0[l+1] && (sum0+=value)
            k<=M1[l+1] && (sum1+=value)
        end
        est0+=sum0/M0[l+1];est1+=sum1/M1[l+1]
        if counts[l+1]==0 && M0[l+1]==1 && !iszero(sum0)
            found+=1
            @printf("event id=%d level=%d pilot_hits=%d M_plugin=%d M_upper=%d sample=%.9g plugin_level=%.9g upper_level=%.9g\n",id,l,counts[l+1],M0[l+1],M1[l+1],sum0,sum0/M0[l+1],sum1/M1[l+1])
        end
    end
    original=trial(scene,L,eps,pilot,id)
    @assert found>0 && est0==original[1] && est1==original[2]
    @printf("reproduced id=%d plugin=%.9g upper=%.9g\n",id,est0,est1)
end
diagnose()
