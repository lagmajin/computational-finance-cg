# Offset diagonal opening edge in a two-dimensional BoxScene pixel.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_edge_offset.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function samplepixel(x,y,offset,seed,L)
    s=0.1+0.08*((x+y)/sqrt(2)-offset)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,0.4*x,s))
    plain_sample(scene,Xoshiro(seed),L)
end

function main()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 101000000 : parse(Int,only(ARGS))
    blocks=20; blockn=10000; L=10
    println("blocks=20 pairs_per_block=10000 L=10 albedo=0.8 normal_angle=45deg")
    println("offset direct_fraction expected_direct opposite_fraction expected_opposite var_ind var_pair efficiency block_ratio_se")
    for offset in (0.0,0.25,0.5,0.75,1.0,1.25)
        independent=Float64[]; paired=Float64[]; ratios=Float64[]; direct=0; opposite=0
        for b in 1:blocks
            rng=Xoshiro(base+b*100+round(Int,offset*100))
            independent_block=zeros(blockn); paired_block=zeros(blockn)
            for i in 1:blockn
                x=2rand(rng)-1; y=2rand(rng)-1; u=2rand(rng)-1; v=2rand(rng)-1
                a=rand(rng,UInt64); seed2=rand(rng,UInt64)
                f1=samplepixel(x,y,offset,a,L)
                independent_block[i]=(f1+samplepixel(u,v,offset,seed2,L))/2
                paired_block[i]=(f1+samplepixel(-x,-y,offset,seed2,L))/2
                first=(x+y)/sqrt(2)-offset>0
                second=(-x-y)/sqrt(2)-offset>0
                if b==1 && i<=50
                    s=0.1+0.08*((x+y)/sqrt(2)-offset)
                    if abs(s-0.1)>1e-12
                        @assert ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,0.4*x,s))[1]==first
                    end
                end
                direct+=first; opposite+=first!=second
            end
            push!(ratios,var(independent_block)/var(paired_block))
            append!(independent,independent_block);append!(paired,paired_block)
        end
        vi=var(independent);vp=var(paired); expected=(1-offset/sqrt(2))^2
        @printf("%.2f %.6f %.6f %.6f %.6f %.9g %.9g %.6f %.6f\n",offset,direct/(blocks*blockn),expected/2,opposite/(blocks*blockn),expected,vi,vp,vi/vp,std(ratios)/sqrt(blocks))
    end
end
main()
