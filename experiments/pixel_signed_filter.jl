# Signed reconstruction filter sampled through its normalized absolute value.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_filter.jl
using ComputationalFinanceCG, Random, Statistics, Printf

kernel(y)=1+2cospi(2y)
const ABS_NORM=1/3+2sqrt(3)/pi

function draw_y(rng)
    attempts=0
    while true
        attempts+=1; y=rand(rng)
        if 3rand(rng)<=abs(kernel(y)); return y,attempts;end
    end
end

function pixelvalue(x,y,seed)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,0.4*x,0.02+0.16*y))
    plain_sample(scene,Xoshiro(seed),10)
end

function main()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 231000000 : parse(Int,only(ARGS))
    grid=100000
    @assert abs(sum(kernel((i-0.5)/grid) for i in 1:grid)/grid-1)<1e-12
    @assert abs(sum(abs(kernel((i-0.5)/grid)) for i in 1:grid)/grid-ABS_NORM)<1e-8
    blocks=20; n=10000; samples=[Float64[],Float64[]]; diffs=Float64[]
    draws=0; accepted=0; direct=zeros(2); negative=0
    for blockid in 1:blocks
        rng=Xoshiro(base+blockid); block=zeros(n,2)
        for i in 1:n
            x=2rand(rng)-1;xx=2rand(rng)-1
            y,attempt1=draw_y(rng);z,attempt2=draw_y(rng)
            a=rand(rng,UInt64);b=rand(rng,UInt64)
            w=ABS_NORM*sign(kernel(y));wz=ABS_NORM*sign(kernel(z))
            f1=pixelvalue(x,y,a);f2=pixelvalue(xx,z,b);fm=pixelvalue(-x,1-y,b)
            block[i,1]=(w*f1+wz*f2)/2
            block[i,2]=(w*f1+w*fm)/2
            direct[1]+=(w*(y>0.5)+wz*(z>0.5))/2
            direct[2]+=(w*(y>0.5)+w*(1-y>0.5))/2
            draws+=attempt1+attempt2;accepted+=2;negative+=kernel(y)<0
            @assert isapprox(kernel(y),kernel(1-y),atol=1e-14)
        end
        append!(samples[1],block[:,1]);append!(samples[2],block[:,2])
        push!(diffs,mean(block[:,2]-block[:,1]))
    end
    variance=var.(samples)
    @printf("blocks=%d pairs_per_block=%d abs_norm=%.9g acceptance=%.9g theoretical_acceptance=%.9g negative_first=%.9g\n",blocks,n,ABS_NORM,accepted/draws,ABS_NORM/3,negative/(blocks*n))
    for j in 1:2
        @printf("%s mean=%.9g pair_variance=%.9g weighted_direct=%.9g variance_ratio=%.9g\n",j==1 ? "independent" : "mirrored",mean(samples[j]),variance[j],direct[j]/(blocks*n),variance[1]/variance[j])
    end
    @printf("mean_difference_mirror_minus_independent=%.9g block_se=%.9g\n",mean(diffs),std(diffs)/sqrt(blocks))
end
if abspath(PROGRAM_FILE)==@__FILE__
    main()
end
