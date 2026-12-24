# Two-dimensional pixel pairing around the opening edge of the BoxScene toy tracer.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_edge_2d.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function pixelvalue2(u,s,seed,L)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,u,s))
    plain_sample(scene,Xoshiro(seed),L)
end

function main()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 81000000 : parse(Int,only(ARGS))
    blocks=20; blockn=10000; L=10; du=0.4; ds=0.08
    for u in (-du,du)
        @assert !ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,u,0.02))[1]
        @assert ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,u,0.18))[1]
    end
    println("blocks=20 pairs_per_block=10000 L=10 albedo=0.8 half_width_u=0.4 half_width_s=0.08")
    println("center_s direct_fraction policy mean variance relative_efficiency block_ratio_se")
    for center in (0.0,0.05,0.1,0.15)
        values=[Float64[] for _ in 1:4]; ratios=[Float64[] for _ in 1:4]; direct=0
        for b in 1:blocks
            rng=Xoshiro(base+b*100+round(Int,center*100)); block=zeros(blockn,4)
            for i in 1:blockn
                u=du*(2rand(rng)-1); s=center+ds*(2rand(rng)-1)
                v=du*(2rand(rng)-1); t=center+ds*(2rand(rng)-1)
                a=rand(rng,UInt64); seed2=rand(rng,UInt64)
                first=pixelvalue2(u,s,a,L)
                # First coordinate is parallel to the horizontal opening edge; second is normal.
                others=((v,t),(-u,s),(u,2center-s),(-u,2center-s))
                for method in 1:4
                    other=pixelvalue2(others[method][1],others[method][2],seed2,L)
                    block[i,method]=(first+other)/2
                end
                direct+=ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,u,s))[1]
            end
            blockvar=[var(block[:,j]) for j in 1:4]
            for j in 1:4
                append!(values[j],block[:,j]); push!(ratios[j],blockvar[1]/blockvar[j])
            end
        end
        vars=var.(values)
        for j in 1:4
            @printf("%.2f %.6f %s %.9g %.9g %.6f %.6f\n",center,direct/(blocks*blockn),("independent","mirror_parallel","mirror_normal","mirror_both")[j],mean(values[j]),vars[j],vars[1]/vars[j],std(ratios[j])/sqrt(blocks))
        end
    end
end
main()
