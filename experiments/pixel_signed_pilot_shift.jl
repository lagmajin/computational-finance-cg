# Pilot allocation sensitivity when the opening edge moves relative to signed strata.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_pilot_shift.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_pilot_allocation.jl")

function shift_sample(rng,stratum,tau)
    y=stratum==1 ? first(draw_positive(rng)) : first(draw_negative(rng))
    x=2rand(rng)-1; seed=rand(rng,UInt64)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,0.4*x,0.1+0.16*(y-tau)))
    plain_sample(scene,Xoshiro(seed),10)
end

function main_shift()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 391000000 : parse(Int,only(ARGS))
    refs=500000;reps=20000;budget=256
    println("reference_per_stratum=500000 pilots=20000 budget=256")
    println("tau vp vn pilot_each policy production mean_plus risk risk_ratio_to_fixed risk_ratio_se extreme_fraction")
    for (idx,tau) in enumerate((0.30,0.50,0.65))
        rp=Xoshiro(base+1000*idx+1);rn=Xoshiro(base+1000*idx+2)
        pos=[shift_sample(rp,1,tau) for _ in 1:refs]
        neg=[shift_sample(rn,2,tau) for _ in 1:refs]
        vp=var(pos);vn=var(neg)
        # In this geometry all negative-support points see direct light at tau=0.30.
        tau==0.30 && @assert all(==(1.0),neg)
        risk(m,n)=POS_MASS^2*vp/n+NEG_MASS^2*vn/(m-n)
        fixed=nplus(budget,1.0,1.0);fixedrisk=risk(budget,fixed)
        @printf("reference tau=%.2f fixed_plus=%d fixed_risk=%.9g\n",tau,fixed,fixedrisk)
        for k in (2,8)
            total=budget-2k;outn=zeros(reps,2);outrisk=zeros(reps,2)
            for rep in 1:reps
                rng=Xoshiro(base+1000000+idx*100000+k*10000+rep)
                p=[shift_sample(rng,1,tau) for _ in 1:k]
                n=[shift_sample(rng,2,tau) for _ in 1:k]
                pv=var(p);nv=var(n);pooled=(pv+nv)/2
                for (j,shrink) in enumerate((0.0,0.5))
                    a=(1-shrink)*pv+shrink*pooled; b=(1-shrink)*nv+shrink*pooled
                    alloc=nplus(total,a,b);outn[rep,j]=alloc;outrisk[rep,j]=risk(total,alloc)
                end
            end
            for j in 1:2
                ratio=outrisk[:,j]./fixedrisk
                extreme=(outn[:,j].==1).|(outn[:,j].==total-1)
                @printf("%.2f %.9g %.9g %d %s %d %.6f %.9g %.6f %.6f %.6f\n",tau,vp,vn,k,j==1 ? "plugin" : "shrink_half",total,mean(outn[:,j]),mean(outrisk[:,j]),mean(ratio),std(ratio)/sqrt(reps),mean(extreme))
            end
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_shift()
end
