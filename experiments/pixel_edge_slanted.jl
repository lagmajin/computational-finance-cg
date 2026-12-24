# Centered diagonal opening edge in a two-dimensional BoxScene pixel.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_edge_slanted.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function point(x,y,a,b)
    u=0.4*x
    s=0.1+0.08*(a*x+b*y)
    return (u,s)
end
function val(x,y,a,b,seed,L)
    u,s=point(x,y,a,b)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,u,s))
    plain_sample(scene,Xoshiro(seed),L)
end

function main()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 91000000 : parse(Int,only(ARGS))
    blocks=20; blockn=10000; L=10
    println("blocks=20 pairs_per_block=10000 L=10 albedo=0.8 centered_edge=1")
    println("angle policy opposite_fraction theoretical_opposite mean variance relative_efficiency block_ratio_se")
    for angle in (15,30,45,60,75)
        a=cosd(angle);b=sind(angle)
        for x in (-1.0,1.0), y in (-1.0,1.0)
            u,s=point(x,y,a,b)
            if abs(s-0.1)>1e-12
                @assert ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,u,s))[1] == (s>0.1)
            end
        end
        values=[Float64[] for _ in 1:4]; ratios=[Float64[] for _ in 1:4]; opposite=zeros(Int,4)
        for blockid in 1:blocks
            rng=Xoshiro(base+blockid*100+angle); block=zeros(blockn,4)
            for i in 1:blockn
                x=2rand(rng)-1; y=2rand(rng)-1; xx=2rand(rng)-1; yy=2rand(rng)-1
                sd1=rand(rng,UInt64);sd2=rand(rng,UInt64)
                first=val(x,y,a,b,sd1,L)
                second=((xx,yy),(-x,y),(x,-y),(-x,-y))
                sign1=a*x+b*y>0
                for j in 1:4
                    p,q=second[j]
                    v=val(p,q,a,b,sd2,L)
                    block[i,j]=(first+v)/2
                    opposite[j]+=sign1 != (a*p+b*q>0)
                end
            end
            v=[var(block[:,j]) for j in 1:4]
            for j in 1:4
                append!(values[j],block[:,j]);push!(ratios[j],v[1]/v[j])
            end
        end
        variance=var.(values)
        # P(|aX|>|bY|) for independent uniform X,Y in [-1,1].
        flipx=a>=b ? 1-b/(2a) : a/(2b)
        flipy=b>=a ? 1-a/(2b) : b/(2a)
        expected=(0.5,flipx,flipy,1.0)
        for j in 1:4
            @printf("%d %s %.6f %.6f %.9g %.9g %.6f %.6f\n",angle,("independent","flip_x","flip_y","flip_both")[j],opposite[j]/(blocks*blockn),expected[j],mean(values[j]),variance[j],variance[1]/variance[j],std(ratios[j])/sqrt(blocks))
        end
    end
end
main()
