# Timing of signed-filter sampling, including rejection and actual paths.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_timing.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_stratified.jl")

function fill_signed!(out, seed, method)
    rng=Xoshiro(seed)
    for i in eachindex(out)
        x=2rand(rng)-1
        if method==1
            z=2rand(rng)-1; y,_=draw_y(rng); t,_=draw_y(rng)
            w1=ABS_NORM*sign(kernel(y))/2; w2=ABS_NORM*sign(kernel(t))/2
        elseif method==2
            z=-x; y,_=draw_y(rng); t=1-y
            w1=ABS_NORM*sign(kernel(y))/2; w2=w1
        else
            z=2rand(rng)-1; y,_=draw_positive(rng); t,_=draw_negative(rng)
            w1=POS_MASS; w2=-NEG_MASS
        end
        a=rand(rng,UInt64);b=rand(rng,UInt64)
        out[i]=w1*pixelvalue(x,y,a)+w2*pixelvalue(z,t,b)
    end
end

function main_timing()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 271000000 : parse(Int,only(ARGS))
    blocks=32; n=10000; buffer=zeros(n)
    for j in 1:3; fill_signed!(buffer,1,j);end
    times=zeros(blocks,3); blockvar=zeros(blocks,3); blockmean=zeros(blocks,3)
    values=[Float64[] for _ in 1:3]
    for b in 1:blocks
        for offset in 0:2
            j=mod(b+offset-1,3)+1
            times[b,j]=@elapsed fill_signed!(buffer,base+b,j)
            blockvar[b,j]=var(buffer);blockmean[b,j]=mean(buffer)
            append!(values[j],buffer)
        end
    end
    variances=var.(values); t=vec(mean(times,dims=1))
    println("blocks=32 pairs_per_block=10000 warmup_excluded=1")
    println("policy mean pair_variance microseconds_per_pair efficiency_time block_ratio_se")
    for j in 1:3
        ratio=variances[1]*t[1]/(variances[j]*t[j])
        br=(blockvar[:,1].*times[:,1])./(blockvar[:,j].*times[:,j])
        @printf("%s %.9g %.9g %.6f %.6f %.6f\n",("independent","mirror","signed_strata")[j],mean(values[j]),variances[j],t[j]/n*1e6,ratio,std(br)/sqrt(blocks))
    end
    for j in 2:3
        dt=(times[:,j].-times[:,1])./n.*1e6
        dm=blockmean[:,j].-blockmean[:,1]
        @printf("paired_%d time_diff_us=%.9g time_se=%.9g mean_diff=%.9g mean_se=%.9g\n",j,mean(dt),std(dt)/sqrt(blocks),mean(dm),std(dm)/sqrt(blocks))
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_timing()
end
