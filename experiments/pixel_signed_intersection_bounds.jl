# Compare preselected variance bounds with a multiplicity-adjusted intersection.
# Generate separate endpoint tables at alpha 0.025 and 0.0125 before running.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_intersection_bounds.jl data/endpoint_tables data/endpoint_tables_split
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_endpoint_bounds.jl")

function main_intersection()
    @assert 2<=length(ARGS)<=3
    normaldir,splitdir=ARGS[1:2];base=length(ARGS)==2 ? 451000000 : parse(Int,ARGS[3])
    refs=500000;reps=20000;budget=256;ks=(2,8,32,64)
    normal=Dict(k=>readupper(normaldir,k,0.025) for k in ks)
    split=Dict(k=>readupper(splitdir,k,0.0125) for k in ks)
    println("reference_per_stratum=500000 pilots=20000 budget=256 global_alpha=0.05")
    println("tau k policy mean_plus risk_ratio_to_fixed ratio_se bound_miss mean_bound_ratio family_miss endpoint_fraction")
    for (idx,tau) in enumerate((0.30,0.50,0.65))
        rp=Xoshiro(base+idx*1000+1);rn=Xoshiro(base+idx*1000+2)
        pos=[shift_sample(rp,1,tau) for _ in 1:refs]
        neg=[shift_sample(rn,2,tau) for _ in 1:refs]
        @assert all(0 .<= pos .<= 1) && all(0 .<= neg .<= 1)
        vp=var(pos);vn=var(neg)
        risk(m,n)=POS_MASS^2*vp/n+NEG_MASS^2*vn/(m-n)
        fixed=nplus(budget,1.0,1.0);fixedrisk=risk(budget,fixed)
        @printf("reference tau=%.2f vp=%.9g vn=%.9g fixed_risk=%.9g\n",tau,vp,vn,fixedrisk)
        for k in ks
            total=budget-2k;ratios=zeros(reps,3);counts=zeros(reps,3);bounds=zeros(reps,3)
            miss=falses(reps,3);family=falses(reps);endpoint_picks=0
            for rep in 1:reps
                rng=Xoshiro(base+1000000+idx*100000+k*10000+rep)
                p=[shift_sample(rng,1,tau) for _ in 1:k]
                n=[shift_sample(rng,2,tau) for _ in 1:k]
                paired=(variance_upper(p,0.025),variance_upper(n,0.025))
                endpoint=(endpoint_upper(p,normal[k]),endpoint_upper(n,normal[k]))
                pair_split=(variance_upper(p,0.0125),variance_upper(n,0.0125))
                end_split=(endpoint_upper(p,split[k]),endpoint_upper(n,split[k]))
                intersect=(min(pair_split[1],end_split[1]),min(pair_split[2],end_split[2]))
                family[rep]=(vp>pair_split[1] || vn>pair_split[2] || vp>end_split[1] || vn>end_split[2])
                endpoint_picks+=(end_split[1]<pair_split[1])+(end_split[2]<pair_split[2])
                for (j,(up,un)) in enumerate((paired,endpoint,intersect))
                    a=nplus(total,up,un);counts[rep,j]=a
                    ratios[rep,j]=risk(total,a)/fixedrisk
                    bounds[rep,j]=(POS_MASS^2*up/a+NEG_MASS^2*un/(total-a))/fixedrisk
                    miss[rep,j]=(vp>up || vn>un)
                    @assert miss[rep,j] || ratios[rep,j]<=bounds[rep,j]+1e-12
                end
            end
            for j in 1:3
                rr=ratios[:,j]
                @printf("%.2f %d %s %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",tau,k,("paired","endpoint","intersection")[j],mean(counts[:,j]),mean(rr),std(rr)/sqrt(reps),mean(miss[:,j]),mean(bounds[:,j]),j==3 ? mean(family) : NaN,j==3 ? endpoint_picks/(2reps) : NaN)
            end
        end
    end
end
main_intersection()
