# Two-fold cross-fitting to reuse samples after choosing pixel pairing.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_pilot_crossfit.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_pilot_selection.jl")

function main_crossfit()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 181000000 : parse(Int,only(ARGS))
    refs=500000; reps=20000; budget=2000
    println("reference_pairs=500000 pilots=20000 primary_ray_budget=2000")
    println("center k production prod_mirror naive_bias naive_bias_se cross_bias cross_bias_se discard_mse naive_mse cross_mse cross_vs_baseline")
    for (idx,center) in enumerate((0.0,0.05,0.1))
        means,vars=reference(center,refs,base+idx*100000)
        mu=means[1]; baseline=vars[1]/(budget÷2)
        for k in (30,100)
            m=(budget-3k)÷2; h=k÷2
            @assert 2h==k && 3k+2m==budget
            dn=zeros(reps); dc=zeros(reps); pn=zeros(reps); pc=zeros(reps); vv=zeros(reps); selected=0
            for rep in 1:reps
                rng=Xoshiro(base+1000000+idx*100000+k*100000+rep)
                ind=zeros(k);mir=zeros(k)
                for i in 1:k; ind[i],mir[i]=samplepair(rng,center); end
                allsel=var(mir)<var(ind); selected+=allsel
                selA=var(@view(mir[1:h]))<var(@view(ind[1:h]))
                selB=var(@view(mir[h+1:k]))<var(@view(ind[h+1:k]))
                naive=allsel ? mean(mir) : mean(ind)
                # Each fold uses a choice made exclusively from the other independent fold.
                first=selB ? mean(@view(mir[1:h])) : mean(@view(ind[1:h]))
                second=selA ? mean(@view(mir[h+1:k])) : mean(@view(ind[h+1:k]))
                cross=(first+second)/2; common=mean(ind)
                dn[rep]=naive-common;dc[rep]=cross-common
                pn[rep]=naive;pc[rep]=cross
                vv[rep]=allsel ? vars[2] : vars[1]
            end
            weight=k/(k+m);prodvar=m*mean(vv)/(k+m)^2
            discard=mean(vv)/m
            naive=mean((weight.*(pn.-mu)).^2)+prodvar
            cross=mean((weight.*(pc.-mu)).^2)+prodvar
            @printf("%.2f %d %d %.6f %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.6f\n",center,k,m,selected/reps,weight*mean(dn),weight*std(dn)/sqrt(reps),weight*mean(dc),weight*std(dc)/sqrt(reps),discard,naive,cross,cross/baseline)
        end
    end
end
main_crossfit()
