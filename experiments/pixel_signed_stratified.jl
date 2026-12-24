# Stratify positive and negative signed-filter contributions with two camera rays.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_stratified.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_filter.jl")
const POS_MASS=(ABS_NORM+1)/2
const NEG_MASS=(ABS_NORM-1)/2

function draw_positive(rng)
    attempts=0
    while true
        attempts+=1; t=(2/3)*rand(rng); y=t<1/3 ? t : t+1/3
        if 3rand(rng)<=kernel(y);return y,attempts;end
    end
end
function draw_negative(rng)
    attempts=0
    while true
        attempts+=1; y=1/3+rand(rng)/3
        if rand(rng)<=-kernel(y);return y,attempts;end
    end
end

function main_stratified()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 251000000 : parse(Int,only(ARGS))
    blocks=20;n=10000;data=[Float64[] for _ in 1:3];diffs=[Float64[] for _ in 1:2]
    direct=zeros(3); attempts=zeros(Int,4)
    @assert isapprox(POS_MASS-NEG_MASS,1,atol=1e-15)
    for blockid in 1:blocks
        rng=Xoshiro(base+blockid); block=zeros(n,3)
        for i in 1:n
            x=2rand(rng)-1;z=2rand(rng)-1
            y1,a1=draw_y(rng);y2,a2=draw_y(rng)
            yp,ap=draw_positive(rng);yn,an=draw_negative(rng)
            seed1=rand(rng,UInt64);seed2=rand(rng,UInt64)
            v1=pixelvalue(x,y1,seed1);v2=pixelvalue(z,y2,seed2)
            vm=pixelvalue(-x,1-y1,seed2)
            vp=pixelvalue(x,yp,seed1);vn=pixelvalue(z,yn,seed2)
            w1=ABS_NORM*sign(kernel(y1));w2=ABS_NORM*sign(kernel(y2))
            block[i,1]=(w1*v1+w2*v2)/2
            block[i,2]=(w1*v1+w1*vm)/2
            block[i,3]=POS_MASS*vp-NEG_MASS*vn
            direct[1]+=(w1*(y1>0.5)+w2*(y2>0.5))/2
            direct[2]+=(w1*(y1>0.5)+w1*(1-y1>0.5))/2
            direct[3]+=POS_MASS*(yp>0.5)-NEG_MASS*(yn>0.5)
            attempts .+= (a1,a2,ap,an)
        end
        for j in 1:3;append!(data[j],block[:,j]);end
        for j in 1:2;push!(diffs[j],mean(block[:,j+1]-block[:,1]));end
    end
    variances=var.(data)
    @printf("blocks=%d pairs_per_block=%d pos_mass=%.9g neg_mass=%.9g accept_abs=%.9g accept_pos=%.9g accept_neg=%.9g\n",blocks,n,POS_MASS,NEG_MASS,2blocks*n/(attempts[1]+attempts[2]),blocks*n/attempts[3],blocks*n/attempts[4])
    println("policy mean pair_variance variance_ratio weighted_direct")
    for j in 1:3
        @printf("%s %.9g %.9g %.6f %.9g\n",("independent","mirror","signed_strata")[j],mean(data[j]),variances[j],variances[1]/variances[j],direct[j]/(blocks*n))
    end
    for j in 1:2
        @printf("difference_%s %.9g se %.9g\n",j==1 ? "mirror" : "signed_strata",mean(diffs[j]),std(diffs[j])/sqrt(blocks))
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_stratified()
end
