# Pixel-direction pairing around the opening edge in the BoxScene toy path tracer.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_edge_antithetic.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function value(s, seed, L)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,0.0,s))
    plain_sample(scene,Xoshiro(seed),L)
end

function main()
    @assert length(ARGS)<=1
    base_seed=isempty(ARGS) ? 51000000 : parse(Int,only(ARGS))
    camera=(0.0,0.0,0.9); L=10; width=0.08; blocks=20; blockn=10000
    @assert ComputationalFinanceCG.trace(camera,(1.0,0.0,0.02))[1] == false
    @assert ComputationalFinanceCG.trace(camera,(1.0,0.0,0.18))[1] == true
    @printf("L=%d half_width=%.4f blocks=%d pairs_per_block=%d albedo=0.8\n",L,width,blocks,blockn)
    println("center direct_fraction mean_ind mean_anti var_ind var_anti var_shared efficiency_anti block_se efficiency_shared block_se")
    for center in (0.00,0.05,0.10,0.15,0.17)
        independent=Float64[]; antithetic=Float64[]; shared=Float64[]
        ratios_ind=Float64[]; ratios_shared=Float64[]; direct=0
        for b in 1:blocks
            rng=Xoshiro(base_seed+b*100+round(Int,center*100))
            a=zeros(blockn); z=zeros(blockn); h=zeros(blockn)
            for i in 1:blockn
                x=center+width*(2rand(rng)-1)
                y=center+width*(2rand(rng)-1)
                seed1=rand(rng,UInt64); seed2=rand(rng,UInt64)
                v1=value(x,seed1,L); v2=value(y,seed2,L)
                va=value(2center-x,seed2,L); vs=value(2center-x,seed1,L)
                a[i]=(v1+v2)/2; z[i]=(v1+va)/2; h[i]=(v1+vs)/2
                direct+=ComputationalFinanceCG.trace(camera,(1.0,0.0,x))[1]
            end
            push!(ratios_ind,var(a)/var(z)); push!(ratios_shared,var(a)/var(h))
            append!(independent,a); append!(antithetic,z); append!(shared,h)
        end
        vi=var(independent); va=var(antithetic); vs=var(shared)
        @printf("%.2f %.6f %.9g %.9g %.9g %.9g %.9g %.6f %.6f %.6f %.6f\n",center,direct/(blocks*blockn),mean(independent),mean(antithetic),vi,va,vs,vi/va,std(ratios_ind)/sqrt(blocks),vi/vs,std(ratios_shared)/sqrt(blocks))
    end
end
main()
