# Actual production after two-sample pilots for signed-filter stratum allocation.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_pilot_real.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_pilot_allocation.jl")

function main_real()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 371000000 : parse(Int,only(ARGS))
    refs=500000; trials=20000; budget=256; k=2; prod=budget-2k
    rp=Xoshiro(base+1);rn=Xoshiro(base+2);pos=zeros(refs);neg=zeros(refs)
    for i in 1:refs;pos[i]=draw_f(rp,1);neg[i]=draw_f(rn,2);end
    vp=var(pos);vn=var(neg)
    ref=POS_MASS*mean(pos)-NEG_MASS*mean(neg)
    refse=sqrt((POS_MASS^2*vp+NEG_MASS^2*vn)/refs)
    outcomes=zeros(trials,3);pred=zeros(trials,3);extreme=falses(trials)
    for rep in 1:trials
        rng=Xoshiro(base+1000000+rep)
        a=[draw_f(rng,1) for _ in 1:k];b=[draw_f(rng,2) for _ in 1:k]
        va=var(a);vb=var(b);pooled=(va+vb)/2
        ns=(nplus(budget,1.0,1.0),nplus(prod,va,vb),nplus(prod,(va+pooled)/2,(vb+pooled)/2))
        totals=(budget,prod,prod); negatives=ntuple(j->totals[j]-ns[j],3)
        extreme[rep]=(ns[2]==1 || negatives[2]==1)
        sumsplus=zeros(3);sumsminus=zeros(3)
        pos_rng=Xoshiro(base+2000000+rep);neg_rng=Xoshiro(base+3000000+rep)
        for i in 1:maximum(ns)
            x=draw_f(pos_rng,1)
            for j in 1:3; i<=ns[j] && (sumsplus[j]+=x);end
        end
        for i in 1:maximum(negatives)
            x=draw_f(neg_rng,2)
            for j in 1:3; i<=negatives[j] && (sumsminus[j]+=x);end
        end
        for j in 1:3
            outcomes[rep,j]=POS_MASS*sumsplus[j]/ns[j]-NEG_MASS*sumsminus[j]/negatives[j]
            pred[rep,j]=POS_MASS^2*vp/ns[j]+NEG_MASS^2*vn/negatives[j]
        end
    end
    @printf("ref_n_each=%d ref=%.9g ref_se=%.9g trials=%d budget=%d pilot_each=%d extreme=%d\n",refs,ref,refse,trials,budget,k,count(extreme))
    println("policy mean rmse sd conditional_rmse abs_err_gt_0.1 abs_err_gt_0.3")
    for j in 1:3
        error=outcomes[:,j].-ref
        @printf("%s %.9g %.9g %.9g %.9g %d %d\n",("fixed_mass","plugin","shrink_half")[j],mean(outcomes[:,j]),sqrt(mean(abs2,error)),std(outcomes[:,j]),sqrt(mean(pred[:,j])),count(abs.(error).>0.1),count(abs.(error).>0.3))
    end
    e=outcomes[:,2].-ref
    @printf("plugin_extreme_squared_error_share=%.9g conditional_variance_share=%.9g\n",sum(abs2,e[extreme])/sum(abs2,e),sum(pred[extreme,2])/sum(pred[:,2]))
end
main_real()
