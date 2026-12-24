# Pixel pairing under an asymmetric nonnegative reconstruction filter.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_asymmetric_filter.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function sample_pixel(x,y,seed,L)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,0.4*x,0.02+0.16*y))
    plain_sample(scene,Xoshiro(seed),L)
end

function main()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 211000000 : parse(Int,only(ARGS))
    blocks=20; n=10000; L=10
    data=[Float64[] for _ in 1:4]; differences=[Float64[] for _ in 1:3]; direct=zeros(4)
    for b in 1:blocks
        rng=Xoshiro(base+b); vals=zeros(n,4)
        for i in 1:n
            x=2rand(rng)-1; x2=2rand(rng)-1
            u=rand(rng); v=rand(rng)
            y=sqrt(u); yi=sqrt(v); yn=1-y; yq=sqrt(1-u)
            a=rand(rng,UInt64);seed2=rand(rng,UInt64)
            first=sample_pixel(x,y,a,L)
            vals[i,1]=(first+sample_pixel(x2,yi,seed2,L))/2
            coord=sample_pixel(-x,yn,seed2,L)
            vals[i,2]=(first+coord)/2
            # Balance mixture q(y)=(2y+2(1-y))/2=1.
            vals[i,4]=y*first+(1-y)*coord
            vals[i,3]=(first+sample_pixel(-x,yq,seed2,L))/2
            direct[1]+=((y>0.5)+(yi>0.5))/2
            direct[2]+=((y>0.5)+(yn>0.5))/2
            direct[3]+=((y>0.5)+(yq>0.5))/2
            direct[4]+=y*(y>0.5)+(1-y)*(yn>0.5)
        end
        for j in 1:4; append!(data[j],vals[:,j]); end
        push!(differences[1],mean(vals[:,2]-vals[:,1]))
        push!(differences[2],mean(vals[:,3]-vals[:,1]))
        push!(differences[3],mean(vals[:,4]-vals[:,1]))
    end
    variance=var.(data)
    println("blocks=20 pairs_per_block=10000 filter_density=2y L=10")
    println("method direct_contribution mean pair_variance variance_ratio_vs_independent")
    for j in 1:4
        @printf("%s %.6f %.9g %.9g %.6f\n",("independent","coordinate_mirror","quantile_mirror","coordinate_balanced")[j],direct[j]/(blocks*n),mean(data[j]),variance[j],variance[1]/variance[j])
    end
    for j in 1:3
        d=differences[j]
        @printf("mean_difference_%s %.9g se %.9g\n",("coordinate","quantile","balanced")[j],mean(d),std(d)/sqrt(blocks))
    end
end
main()
