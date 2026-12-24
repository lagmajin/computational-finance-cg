# Pilot-based positive/negative allocation with a fixed total ray budget.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_pilot_allocation.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_allocation.jl")

function nplus(total,vp,vn)
    a=POS_MASS*sqrt(max(vp,0));b=NEG_MASS*sqrt(max(vn,0))
    fraction=(a+b)>0 ? a/(a+b) : POS_MASS/(POS_MASS+NEG_MASS)
    clamp(round(Int,total*fraction),1,total-1)
end

function main_pilot()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 351000000 : parse(Int,only(ARGS))
    refn=500000; reps=20000; budget=256
    pos=zeros(refn);neg=zeros(refn);rp=Xoshiro(base+1);rn=Xoshiro(base+2)
    for i in 1:refn;pos[i]=draw_f(rp,1);neg[i]=draw_f(rn,2);end
    vp=var(pos);vn=var(neg)
    risk(total,n)=POS_MASS^2*vp/n+NEG_MASS^2*vn/(total-n)
    fixed=nplus(budget,1.0,1.0); oracle=nplus(budget,vp,vn)
    @printf("ref_n=%d vp=%.9g vn=%.9g budget=%d fixed_plus=%d fixed_risk=%.9g oracle_plus=%d oracle_risk=%.9g reps=%d\n",refn,vp,vn,budget,fixed,risk(budget,fixed),oracle,risk(budget,oracle),reps)
    println("pilot_each production policy mean_plus min_plus max_plus mean_risk risk_ratio_to_fixed risk_ratio_se extreme_fraction extreme_risk_share")
    for k in (2,4,8,16,32,64)
        total=budget-2k;@assert total>1
        outplus=zeros(reps,2);outrisk=zeros(reps,2)
        for rep in 1:reps
            rng=Xoshiro(base+1000000+k*100000+rep)
            plus=[draw_f(rng,1) for _ in 1:k]
            minus=[draw_f(rng,2) for _ in 1:k]
            pv=var(plus);nv=var(minus); pooled=(pv+nv)/2
            for (j,shrink) in enumerate((0.0,0.5))
                a=(1-shrink)*pv+shrink*pooled
                b=(1-shrink)*nv+shrink*pooled
                n=nplus(total,a,b)
                outplus[rep,j]=n;outrisk[rep,j]=risk(total,n)
            end
        end
        for j in 1:2
            rr=outrisk[:,j]./risk(budget,fixed)
            extreme=(outplus[:,j].==1).|(outplus[:,j].==total-1)
            share=sum(outrisk[extreme,j])/sum(outrisk[:,j])
            @printf("%d %d %s %.6f %.0f %.0f %.9g %.6f %.6f %.6f %.6f\n",k,total,j==1 ? "plugin" : "shrink_half",mean(outplus[:,j]),minimum(outplus[:,j]),maximum(outplus[:,j]),mean(outrisk[:,j]),mean(rr),std(rr)/sqrt(reps),mean(extreme),share)
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_pilot()
end
