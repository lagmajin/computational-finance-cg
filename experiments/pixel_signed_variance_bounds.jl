# Fixed-sample two-stratum variance bounds for signed-filter allocation.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_variance_bounds.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_pilot_shift.jl")

function variance_upper(x,alpha=0.05/2)
    k=length(x); @assert iseven(k) && k>=2 && all(0 .<= x .<= 1) && 0<alpha<1
    m=k÷2
    paired=sum((x[2i-1]-x[2i])^2/2 for i in 1:m)/m
    # Pair difference is in [0,1/2], has expectation Var(X).
    radius=0.5*sqrt(log(1/alpha)/(2m))
    min(0.25,paired+radius)
end

function main_bounds()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 411000000 : parse(Int,only(ARGS))
    refs=500000;reps=20000;budget=256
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
        @printf("reference tau=%.2f vp=%.9g vn=%.9g fixed_plus=%d fixed_risk=%.9g\n",tau,vp,vn,fixed,fixedrisk)
        for k in (2,8,32,64)
            total=budget-2k
            ratios=zeros(reps,3);counts=zeros(reps,3);bounds=zeros(reps);miss=falses(reps)
            for rep in 1:reps
                rng=Xoshiro(base+1000000+idx*100000+k*10000+rep)
                p=[shift_sample(rng,1,tau) for _ in 1:k]
                n=[shift_sample(rng,2,tau) for _ in 1:k]
                pv=var(p);nv=var(n);pool=(pv+nv)/2
                up=variance_upper(p);un=variance_upper(n)
                a=(nplus(total,pv,nv),nplus(total,(pv+pool)/2,(nv+pool)/2),nplus(total,up,un))
                miss[rep]=vp>up || vn>un
                for j in 1:3
                    counts[rep,j]=a[j];ratios[rep,j]=risk(total,a[j])/fixedrisk
                end
                bounds[rep]=POS_MASS^2*up/a[3]+NEG_MASS^2*un/(total-a[3])
                @assert miss[rep] || risk(total,a[3])<=bounds[rep]+1e-12
            end
            for j in 1:3
                rr=ratios[:,j]
                @printf("%.2f %d %s %.6f %.6f %.6f %.6f %.6f\n",tau,k,("plugin","shrink_half","pair_upper")[j],mean(counts[:,j]),mean(rr),std(rr)/sqrt(reps),j==3 ? mean(miss) : NaN,j==3 ? mean(bounds)/fixedrisk : NaN)
            end
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_bounds()
end
