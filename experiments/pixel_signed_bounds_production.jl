# Actual signed-filter production after fixed-sample variance-bound allocation.
# Generate alpha .025 and .0125 tables with pixel_signed_endpoint_tables.py first.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_bounds_production.jl data/endpoint_tables data/endpoint_tables_split
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_endpoint_bounds.jl")

function main_real_bounds()
    @assert 2<=length(ARGS)<=3
    normaldir,splitdir=ARGS[1:2];base=length(ARGS)==2 ? 471000000 : parse(Int,ARGS[3])
    refs=500000; trials=12000; budget=256;ks=(32,64)
    normal=Dict(k=>readupper(normaldir,k,0.025) for k in ks)
    split=Dict(k=>readupper(splitdir,k,0.0125) for k in ks)
    println("reference_per_stratum=500000 trials=12000 ray_budget=256")
    println("tau k policy mean rmse conditional_rmse mean_bound_sd ref_bound_miss error_exceeds_bound_sd")
    for (idx,tau) in enumerate((0.30,0.50))
        rp=Xoshiro(base+1000idx+1);rn=Xoshiro(base+1000idx+2)
        pos=[shift_sample(rp,1,tau) for _ in 1:refs];neg=[shift_sample(rn,2,tau) for _ in 1:refs]
        vp=var(pos);vn=var(neg);ref=POS_MASS*mean(pos)-NEG_MASS*mean(neg)
        refse=sqrt((POS_MASS^2*vp+NEG_MASS^2*vn)/refs)
        @printf("reference tau=%.2f mean=%.9g se=%.9g vp=%.9g vn=%.9g\n",tau,ref,refse,vp,vn)
        for k in ks
            m=budget-2k;outcomes=zeros(trials,4);pred=zeros(trials,4);bounds=fill(NaN,trials,4);miss=falses(trials,4)
            for rep in 1:trials
                rng=Xoshiro(base+1000000+idx*1000000+k*30000+rep)
                p=[shift_sample(rng,1,tau) for _ in 1:k];n=[shift_sample(rng,2,tau) for _ in 1:k]
                paired=(variance_upper(p,0.025),variance_upper(n,0.025))
                endpoint=(endpoint_upper(p,normal[k]),endpoint_upper(n,normal[k]))
                intersect=(min(variance_upper(p,0.0125),endpoint_upper(p,split[k])),min(variance_upper(n,0.0125),endpoint_upper(n,split[k])))
                ups=(paired,endpoint,intersect)
                plus=(nplus(budget,1.0,1.0),[nplus(m,u[1],u[2]) for u in ups]...)
                totals=(budget,m,m,m);minus=ntuple(j->totals[j]-plus[j],4)
                for j in 2:4
                    up,un=ups[j-1]
                    bounds[rep,j]=POS_MASS^2*up/plus[j]+NEG_MASS^2*un/minus[j]
                    miss[rep,j]=vp>up || vn>un
                end
                sump=zeros(4);sumn=zeros(4)
                rgp=Xoshiro(base+20000000+idx*1000000+k*30000+rep)
                rgn=Xoshiro(base+30000000+idx*1000000+k*30000+rep)
                for i in 1:maximum(plus)
                    x=shift_sample(rgp,1,tau)
                    for j in 1:4;i<=plus[j] && (sump[j]+=x);end
                end
                for i in 1:maximum(minus)
                    x=shift_sample(rgn,2,tau)
                    for j in 1:4;i<=minus[j] && (sumn[j]+=x);end
                end
                for j in 1:4
                    outcomes[rep,j]=POS_MASS*sump[j]/plus[j]-NEG_MASS*sumn[j]/minus[j]
                    pred[rep,j]=POS_MASS^2*vp/plus[j]+NEG_MASS^2*vn/minus[j]
                    @assert j==1 || miss[rep,j] || pred[rep,j]<=bounds[rep,j]+1e-12
                end
            end
            for j in 1:4
                error=outcomes[:,j].-ref
                err_exceed=j==1 ? -1 : count(error.^2 .> bounds[:,j])
                @printf("%.2f %d %s %.9g %.9g %.9g %.9g %d %d\n",tau,k,("fixed_mass","paired","endpoint","intersection")[j],mean(outcomes[:,j]),sqrt(mean(abs2,error)),sqrt(mean(pred[:,j])),j==1 ? NaN : mean(sqrt.(bounds[:,j])),j==1 ? -1 : count(miss[:,j]),err_exceed)
            end
        end
    end
end
main_real_bounds()
