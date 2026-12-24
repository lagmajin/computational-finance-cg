# Timing of existing delta_sample and a bounce-counted equivalent.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_bounce_timing.jl
using ComputationalFinanceCG, Random, Statistics, Printf, LinearAlgebra
include("mlmc_bounce_cost.jl")

function bench(scene,l,seed,n,measure_bounces)
    rng=Xoshiro(seed); sumvalue=0.0; hops=0
    start=time_ns()
    if measure_bounces
        for _ in 1:n
            x,b=counted_delta(scene,rng,l);sumvalue+=x;hops+=b
        end
    else
        for _ in 1:n
            sumvalue+=delta_sample(scene,rng,l)
        end
    end
    elapsed=(time_ns()-start)/n
    return (elapsed,sumvalue,hops/n)
end

function main()
    scene=BoxScene(albedo=0.9,env=1.0);n=100_000;reps=7
    levels=(0,1,2,5,10,20,30,40)
    # Compile both paths, then rotate the timing order across levels and methods.
    bench(scene,0,1,1000,false);bench(scene,0,1,1000,true)
    uncounted=Dict(l=>Float64[] for l in levels)
    counted=Dict(l=>Float64[] for l in levels)
    hops=Dict(l=>Float64[] for l in levels)
    for rep in 1:reps
        rotated=circshift(collect(levels),rep-1)
        for l in rotated
            seed=8800000+rep*100+l
            if isodd(rep)
                a=bench(scene,l,seed,n,false);b=bench(scene,l,seed,n,true)
            else
                b=bench(scene,l,seed,n,true);a=bench(scene,l,seed,n,false)
            end
            @assert a[2]==b[2]
            push!(uncounted[l],a[1]);push!(counted[l],b[1]);push!(hops[l],b[3])
        end
    end
    println("level proxy mean_bounces original_ns counted_ns min_original max_original")
    for l in levels
        @printf("%d %d %.6f %.3f %.3f %.3f %.3f\n",l,l+1,mean(hops[l]),median(uncounted[l]),median(counted[l]),minimum(uncounted[l]),maximum(uncounted[l]))
    end
    C=[mean(hops[l]) for l in levels]; y=[median(uncounted[l]) for l in levels]
    X=hcat(ones(length(C)),C); coeff=X\y
    @printf("descriptive_fit intercept_ns=%.6f per_bounce_ns=%.6f\n",coeff[1],coeff[2])
end
main()
