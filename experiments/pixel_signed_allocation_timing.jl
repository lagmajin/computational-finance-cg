# Time fixed 16-ray signed-filter allocations, including rejection and path sampling.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_allocation_timing.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_allocation.jl")

function fill_estimates!(out, seed, nplus)
    rng=Xoshiro(seed); n=16
    for i in eachindex(out)
        if nplus==0
            s=0.0
            for _ in 1:n; s+=draw_f(rng,0);end
            out[i]=s/n
        else
            plus=0.0;minus=0.0
            for _ in 1:nplus;plus+=draw_f(rng,1);end
            for _ in 1:(n-nplus);minus+=draw_f(rng,2);end
            out[i]=POS_MASS*plus/nplus-NEG_MASS*minus/(n-nplus)
        end
    end
end

function main_timing()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 331000000 : parse(Int,only(ARGS))
    blocks=32; n=2000; choices=(0,8,13,14,15); J=length(choices); buffer=zeros(n)
    for c in choices;fill_estimates!(buffer,1,c);end
    times=zeros(blocks,J);blockvar=zeros(blocks,J); values=[Float64[] for _ in 1:J]
    for b in 1:blocks
        for offset in 0:J-1
            j=mod(b+offset-1,J)+1
            times[b,j]=@elapsed fill_estimates!(buffer,base+b,choices[j])
            blockvar[b,j]=var(buffer);append!(values[j],buffer)
        end
    end
    variance=var.(values);t=vec(mean(times,dims=1))
    println("blocks=32 estimates_per_block=2000 rays_per_estimate=16 warmup_excluded=1")
    println("plus minus mean variance microseconds_per_estimate efficiency_vs_equal block_ratio_se")
    for j in 1:J
        ratio=variance[2]*t[2]/(variance[j]*t[j])
        br=(blockvar[:,2].*times[:,2])./(blockvar[:,j].*times[:,j])
        @printf("%d %d %.9g %.9g %.6f %.6f %.6f\n",choices[j],choices[j]==0 ? 0 : 16-choices[j],mean(values[j]),variance[j],t[j]/n*1e6,ratio,std(br)/sqrt(blocks))
    end
    for j in (3,4,5)
        dt=(times[:,j].-times[:,2])./n.*1e6
        @printf("time_minus_equal plus=%d diff_us=%.9g se=%.9g\n",choices[j],mean(dt),std(dt)/sqrt(blocks))
    end
end
main_timing()
