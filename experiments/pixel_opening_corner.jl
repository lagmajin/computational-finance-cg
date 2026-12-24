# A box opening corner produces a kinked edge inside a two-dimensional pixel.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_opening_corner.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function pixelcorner(x,y,h,seed,L)
    u=1+0.3*x; s=0.1+h*y
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,u,s))
    plain_sample(scene,Xoshiro(seed),L)
end

function directcorner(x,y,h)
    u=1+0.3*x; s=0.1+h*y
    s>0.1*max(1.0,u)
end

function main()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 111000000 : parse(Int,only(ARGS))
    blocks=20; blockn=10000; L=10
    println("blocks=20 pairs_per_block=10000 L=10 albedo=0.8 camera_at_opening_corner=1")
    println("half_s kink_ratio policy direct_fraction theory_direct opposite_fraction mean variance efficiency block_ratio_se")
    for h in (0.12,0.06,0.03,0.015)
        kappa=0.03/h
        expected_p=kappa<=1 ? 0.5-kappa/8 : 0.25+1/(8kappa)
        values=[Float64[] for _ in 1:4]; ratios=[Float64[] for _ in 1:4]
        direct=0; opposite=zeros(Int,4)
        for b in 1:blocks
            rng=Xoshiro(base+b*100+round(Int,h*1000)); block=zeros(blockn,4)
            for i in 1:blockn
                x=2rand(rng)-1; y=2rand(rng)-1; xx=2rand(rng)-1; yy=2rand(rng)-1
                a=rand(rng,UInt64);seed2=rand(rng,UInt64)
                first=pixelcorner(x,y,h,a,L); isdirect=directcorner(x,y,h)
                second=((xx,yy),(-x,y),(x,-y),(-x,-y))
                for j in 1:4
                    p,q=second[j]
                    block[i,j]=(first+pixelcorner(p,q,h,seed2,L))/2
                    opposite[j]+=isdirect!=directcorner(p,q,h)
                end
                direct+=isdirect
                if b==1 && i<=100
                    u=1+0.3*x; s=0.1+h*y
                    if abs(s-0.1*max(1.0,u))>1e-12
                        @assert ComputationalFinanceCG.trace((0.0,0.0,0.9),(1.0,u,s))[1]==isdirect
                    end
                end
            end
            v=[var(block[:,j]) for j in 1:4]
            for j in 1:4
                append!(values[j],block[:,j]);push!(ratios[j],v[1]/v[j])
            end
        end
        v=var.(values)
        for j in 1:4
            @printf("%.3f %.2f %s %.6f %.6f %.6f %.9g %.9g %.6f %.6f\n",h,kappa,("independent","flip_x","flip_y","flip_both")[j],direct/(blocks*blockn),expected_p,opposite[j]/(blocks*blockn),mean(values[j]),v[j],v[1]/v[j],std(ratios[j])/sqrt(blocks))
        end
    end
end
main()
