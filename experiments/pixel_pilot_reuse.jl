# Selection bias from reusing pilot samples for the selected pixel pairing method.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_pilot_reuse.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_pilot_selection.jl")

function main_reuse()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 161000000 : parse(Int,only(ARGS))
    refs=500000; reps=20000; budget=2000
    println("reference_pairs=500000 pilots=20000 primary_ray_budget=2000")
    println("center k production mirror_selected pilot_delta pilot_delta_se final_bias final_bias_se no_reuse_risk reuse_risk risk_ratio_to_baseline")
    for (idx,center) in enumerate((0.0,0.05,0.1))
        refmeans,refvars=reference(center,refs,base+idx*100000)
        mu=refmeans[1]; baseline=refvars[1]/(budget÷2)
        for k in (10,30,100)
            m=(budget-3k)÷2; @assert m>0 && 3k+2m==budget
            deltas=zeros(reps); chosenmeans=zeros(reps); prodvars=zeros(reps); selected=0
            for rep in 1:reps
                rng=Xoshiro(base+1000000+idx*100000+k*100000+rep)
                ind=zeros(k); mirrored=zeros(k)
                for i in 1:k; ind[i],mirrored[i]=samplepair(rng,center); end
                choose=var(mirrored)<var(ind); selected+=choose
                mi=mean(ind); mm=mean(mirrored)
                chosenmeans[rep]=choose ? mm : mi
                deltas[rep]=chosenmeans[rep]-mi
                prodvars[rep]=choose ? refvars[2] : refvars[1]
            end
            weight=k/(k+m)
            no_reuse=mean(prodvars)/m
            # True-mean proxy and future variances are independently estimated.
            reuse=mean((weight.*(chosenmeans.-mu)).^2)+m*mean(prodvars)/(k+m)^2
            d=mean(deltas);se=std(deltas)/sqrt(reps)
            @printf("%.2f %d %d %.6f %.9g %.9g %.9g %.9g %.9g %.9g %.6f\n",center,k,m,selected/reps,d,se,weight*d,weight*se,no_reuse,reuse,reuse/baseline)
        end
    end
end
main_reuse()
