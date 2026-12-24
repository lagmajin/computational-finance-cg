# Compare bounded paired-difference and endpoint-count variance upper bounds.
# Generate tables using pixel_signed_endpoint_tables.py; do not choose after seeing data without correction.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_endpoint_bounds.jl data/endpoint_tables
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_variance_bounds.jl")

function readupper(dir,k,alpha=0.05/2)
    lines=readlines(joinpath(dir,"upper_$k.csv"))
    @assert first(lines)=="k,upper" && length(lines)==k+2
    fields=[split(lines[i+2],',') for i in 0:k]
    @assert all(length(fields[i+1])==2 && parse(Int,fields[i+1][1])==i for i in 0:k)
    u=[parse(Float64,fields[i+1][2]) for i in 0:k]
    @assert all(isfinite,u) && issorted(u) && u[end]==1
    @assert isapprox(u[1],-expm1(log(alpha)/k),rtol=1e-11)
    u
end

function endpoint_upper(x,table)
    @assert all(0 .<= x .<= 1)
    departures=count(!=(1.0),x)
    q=min(table[departures+1],0.5)
    q*(1-q)
end

function main_endpoint()
    @assert 1<=length(ARGS)<=2
    dir=ARGS[1];base=length(ARGS)==1 ? 431000000 : parse(Int,ARGS[2])
    refs=500000;reps=20000;budget=256; ks=(2,8,32,64)
    tables=Dict(k=>readupper(dir,k) for k in ks)
    println("reference_per_stratum=500000 pilots=20000 budget=256 alpha=0.05")
    println("tau k policy mean_plus risk_ratio_to_fixed ratio_se bound_miss mean_bound_ratio")
    for (idx,tau) in enumerate((0.30,0.50,0.65))
        rp=Xoshiro(base+1000*idx+1);rn=Xoshiro(base+1000*idx+2)
        pos=[shift_sample(rp,1,tau) for _ in 1:refs]
        neg=[shift_sample(rn,2,tau) for _ in 1:refs]
        @assert all(0 .<= pos .<= 1) && all(0 .<= neg .<= 1)
        vp=var(pos);vn=var(neg)
        risk(m,n)=POS_MASS^2*vp/n+NEG_MASS^2*vn/(m-n)
        fixed=nplus(budget,1.0,1.0);fixedrisk=risk(budget,fixed)
        @printf("reference tau=%.2f vp=%.9g vn=%.9g fixed_risk=%.9g\n",tau,vp,vn,fixedrisk)
        for k in ks
            total=budget-2k;ratio=zeros(reps,2);ns=zeros(reps,2);bounds=zeros(reps,2);miss=falses(reps,2)
            for rep in 1:reps
                rng=Xoshiro(base+1000000+idx*100000+k*10000+rep)
                p=[shift_sample(rng,1,tau) for _ in 1:k]
                n=[shift_sample(rng,2,tau) for _ in 1:k]
                ups=((variance_upper(p),variance_upper(n)),(endpoint_upper(p,tables[k]),endpoint_upper(n,tables[k])))
                for j in 1:2
                    up,un=ups[j];a=nplus(total,up,un)
                    ns[rep,j]=a; ratio[rep,j]=risk(total,a)/fixedrisk
                    bounds[rep,j]=(POS_MASS^2*up/a+NEG_MASS^2*un/(total-a))/fixedrisk
                    miss[rep,j]=(vp>up || vn>un)
                    @assert miss[rep,j] || ratio[rep,j]<=bounds[rep,j]+1e-12
                end
            end
            for j in 1:2
                rr=ratio[:,j]
                @printf("%.2f %d %s %.6f %.6f %.6f %.6f %.6f\n",tau,k,j==1 ? "paired" : "endpoint",mean(ns[:,j]),mean(rr),std(rr)/sqrt(reps),mean(miss[:,j]),mean(bounds[:,j]))
            end
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_endpoint()
end
