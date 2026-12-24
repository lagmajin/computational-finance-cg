# Independent escape-depth probabilities for the BoxScene high-albedo model.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_level_reference.jl > data/mlmc_level_reference.csv
using ComputationalFinanceCG,Random,Printf
function reference()
    scene=BoxScene(albedo=0.99,env=1.0); L=40;n=5_000_000
    seed=isempty(ARGS) ? 19000000 : parse(Int,only(ARGS)); rng=Xoshiro(seed)
    for seed in 1:100, l in 0:L
        a=Xoshiro(seed);b=Xoshiro(seed)
        @assert path_values(scene,a,L)[l+1]==delta_sample(scene,b,l)
    end
    counts=zeros(Int,L+1);censored=0
    for _ in 1:n
        values=path_values(scene,rng,L)
        idx=findfirst(!iszero,values)
        if isnothing(idx)
            censored+=1
        else
            counts[idx]+=1
        end
    end
    @assert sum(counts)+censored==n
    println("level,count,total")
    for l in 0:L
        @printf("%d,%d,%d\n",l,counts[l+1],n)
    end
end
reference()
