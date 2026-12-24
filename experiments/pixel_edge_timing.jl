# End-to-end CPU cost and variance of subpixel antithetics in the BoxScene toy tracer.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_edge_timing.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function pixelvalue(s, seed, L)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,0.0,s))
    plain_sample(scene,Xoshiro(seed),L)
end

function fillpairs!(out,center,width,L,seed,method)
    rng=Xoshiro(seed)
    for i in eachindex(out)
        x=center+width*(2rand(rng)-1)
        # Draw the independent alternative even in paired modes, keeping RNG prefixes equal.
        z=center+width*(2rand(rng)-1)
        a=rand(rng,UInt64); b=rand(rng,UInt64)
        y=method==1 ? z : 2center-x
        b=method==3 ? a : b
        out[i]=(pixelvalue(x,a,L)+pixelvalue(y,b,L))/2
    end
end

function main()
    @assert length(ARGS)<=1
    base_seed=isempty(ARGS) ? 61000000 : parse(Int,only(ARGS))
    blocks=32; n=10000; L=10; width=0.08
    @assert ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,0.0,0.02))[1]==false
    @assert ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,0.0,0.18))[1]==true
    println("blocks=32 pairs_per_block=10000 albedo=0.8 L=10 width=0.08")
    println("center method mean variance microseconds_per_pair efficiency_time block_ratio_se")
    buffer=zeros(n)
    for method in 1:3; fillpairs!(buffer,0.1,width,L,1,method); end
    for center in (0.0,0.05,0.1)
        values=[Float64[] for _ in 1:3]; time=zeros(blocks,3); blockvar=zeros(blocks,3)
        for block in 1:blocks
            # Rotate all methods at each block to reduce ordering effects.
            for offset in 0:2
                method=mod(block+offset-1,3)+1
                seed=base_seed+block*100+round(Int,center*100)
                time[block,method]=@elapsed fillpairs!(buffer,center,width,L,seed,method)
                blockvar[block,method]=var(buffer)
                append!(values[method],buffer)
            end
        end
        variances=var.(values); average_time=vec(mean(time,dims=1))
        for method in 1:3
            ratio=variances[1]*average_time[1]/(variances[method]*average_time[method])
            br=(blockvar[:,1].*time[:,1])./(blockvar[:,method].*time[:,method])
            @printf("%.2f %s %.9g %.9g %.6f %.6f %.6f\n",center,("independent","mirror_independent","mirror_shared")[method],mean(values[method]),variances[method],average_time[method]/n*1e6,ratio,std(br)/sqrt(blocks))
        end
        for method in 2:3
            d=time[:,method].-time[:,1]
            @printf("paired_time_diff center=%.2f method=%d us_per_pair=%.6f se=%.6f\n",center,method,mean(d)/n*1e6,std(d)/sqrt(blocks)/n*1e6)
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main()
end
