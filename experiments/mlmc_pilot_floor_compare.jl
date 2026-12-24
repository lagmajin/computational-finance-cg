# One-level conditional risk and sample-count comparison, not a full MLMC run.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_pilot_floor_compare.jl
using ComputationalFinanceCG, Random, Printf

function experiment()
    scene=BoxScene(albedo=0.9,env=1.0)
    nref=2_000_000; pilot=2000; reps=3000; tau=5e-5
    println("level refhits pref pref_se strategy zero_pilot mean_M mean_cost conditional_rmse nominal_rmse fail_fraction")
    for level in (30,40)
        rrng=Xoshiro(5100000+level)
        hits=sum(!iszero(delta_sample(scene,rrng,level)) for _ in 1:nref)
        p=hits/nref; w=scene.albedo^(level+1)*scene.env
        vref=w^2*p*(1-p)
        pu=-expm1(log(0.05)/pilot)
        vupper=w^2*pu*(1-pu)
        results=Dict(name => (M=0.0, risk=0.0, nominal=0.0,fail=0) for name in (:plugin,:min50,:zero_upper))
        rng=Xoshiro(5200000+level); zeros=0
        for _ in 1:reps
            k=sum(!iszero(delta_sample(scene,rng,level)) for _ in 1:pilot)
            zeros+=k==0
            phat=k/pilot
            vhat=w^2*phat*(1-phat)*pilot/(pilot-1)
            for name in (:plugin,:min50,:zero_upper)
                used = name==:zero_upper && k==0 ? vupper : vhat
                floor = name==:min50 ? 50 : 1
                M=max(floor,ceil(Int,used/tau^2))
                previous=results[name]
                results[name]=(M=previous.M+M, risk=previous.risk+vref/M,
                               nominal=previous.nominal+used/M, fail=previous.fail+(vref/M>tau^2))
            end
        end
        for name in (:plugin,:min50,:zero_upper)
            r=results[name]
            @printf("%d %d %.9g %.9g %s %.6f %.4f %.4f %.9g %.9g %.6f\n",level,hits,p,sqrt(p*(1-p)/nref),string(name),zeros/reps,r.M/reps,pilot+r.M/reps,sqrt(r.risk/reps),sqrt(r.nominal/reps),r.fail/reps)
        end
    end
end
experiment()
