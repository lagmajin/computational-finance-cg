# Probability that rare, nonzero deep-level samples are missed by the pilot.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_pilot_zeros.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function run()
    scene=BoxScene(albedo=0.9,env=1.0)
    nref=1_000_000; repeats=1000
    println("level nref hits p se weight variance sqrtvariance")
    for l in (20,30,40)
        rng=Xoshiro(900000+l)
        hits=sum(!iszero(delta_sample(scene,rng,l)) for _ in 1:nref)
        p=hits/nref
        weight=scene.albedo^(l+1)*scene.env
        v=weight^2*p*(1-p)
        @printf("ref %d %d %d %.9g %.9g %.9g %.9g %.9g\n",l,nref,hits,p,sqrt(p*(1-p)/nref),weight,v,sqrt(v))
        for n in (100,500,2000)
            rng=Xoshiro(1100000+l*10000+n)
            zero=0; meanhits=0.0
            for rep in 1:repeats
                count=sum(!iszero(delta_sample(scene,rng,l)) for _ in 1:n)
                zero += count==0 || count==n
                meanhits += count
            end
            # Plug-in prediction uses a finite, independent p estimate.
            pred=(1-p)^n+p^n
            upper=-expm1(log(0.05)/n)
            upper_std=weight*sqrt(upper*(1-upper))
            @printf("pilot %d %d %d %d %.9g %.9g %.9g upperp=%.9g upperstd=%.9g\n",l,n,repeats,zero,zero/repeats,pred,meanhits/repeats,upper,upper_std)
        end
    end
end
run()
# Synthetic check of the currently implemented allocation for an all-zero level.
let rng=Xoshiro(7)
    result=mlmc_run(l -> l==1 ? 0.0 : rand(rng),1; eps=0.1,pilot=100)
    @assert result.V[2]==0 && result.M[2]==1
    println("allocation_sanity zero_variance_M=",result.M[2])
end
