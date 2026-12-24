# Pilot-selected pixel pairing with independently generated production samples.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_pilot_production.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_pilot_selection.jl")

function main_production()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 141000000 : parse(Int,only(ARGS))
    reps=1200; budget=2000; refn=500000
    println("trials=1200 reference_pairs=500000 total_primary_rays=2000")
    println("center k ref ref_se selected baseline_rmse adaptive_rmse squared_error_ratio difference difference_se")
    for (idx,center) in enumerate((0.0,0.05,0.1))
        refmean,refvar=reference(center,refn,base+idx*100000)
        ref=refmean[1];refse=sqrt(refvar[1]/refn)
        for k in (30,100)
            M=(budget-3k)÷2; @assert M>0 && 3k+2M==budget
            base_err=zeros(reps);adapt_err=zeros(reps);selected=0
            for rep in 1:reps
                pilot_rng=Xoshiro(base+1000000+idx*100000+k*1000+rep)
                vi=zeros(k);vm=zeros(k)
                for i in 1:k; vi[i],vm[i]=samplepair(pilot_rng,center);end
                chosen=var(vm)<var(vi);selected+=chosen
                prod_rng=Xoshiro(base+10000000+idx*100000+k*1000+rep)
                firstsum=0.0;secondsum=0.0
                for i in 1:(budget÷2)
                    ind,mir=samplepair(prod_rng,center)
                    firstsum+=ind
                    if i<=M; secondsum+=chosen ? mir : ind; end
                end
                base_err[rep]=firstsum/(budget÷2)-ref
                adapt_err[rep]=secondsum/M-ref
            end
            delta=adapt_err.^2 .- base_err.^2
            @printf("%.2f %d %.9g %.9g %.6f %.9g %.9g %.6f %.9g %.9g\n",center,k,ref,refse,selected/reps,sqrt(mean(abs2,base_err)),sqrt(mean(abs2,adapt_err)),mean(abs2,adapt_err)/mean(abs2,base_err),mean(delta),std(delta)/sqrt(reps))
        end
    end
end
main_production()
