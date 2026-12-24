# Fixed 16-ray signed-filter allocations, chosen with independent reference data.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_allocation.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_stratified.jl")

function draw_f(rng, stratum)
    y = if stratum==1
        first(draw_positive(rng))
    elseif stratum==2
        first(draw_negative(rng))
    else
        first(draw_y(rng))
    end
    x=2rand(rng)-1; seed=rand(rng,UInt64)
    f=pixelvalue(x,y,seed)
    stratum==0 ? ABS_NORM*sign(kernel(y))*f : f
end

function main_allocation()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 311000000 : parse(Int,only(ARGS))
    refn=500000;ray_budget=16;blocks=20; reps=1000
    refs=zeros(refn,3)
    for j in 1:3
        rng=Xoshiro(base+1000+j)
        for i in 1:refn; refs[i,j]=draw_f(rng,j==3 ? 0 : j);end
    end
    mu=POS_MASS*mean(refs[:,1])-NEG_MASS*mean(refs[:,2])
    vp=var(refs[:,1]);vn=var(refs[:,2]);vb=var(refs[:,3])
    predicted(nplus)=POS_MASS^2*vp/nplus+NEG_MASS^2*vn/(ray_budget-nplus)
    best=argmin([predicted(n) for n in 1:ray_budget-1])
    @printf("ref_n=%d mean=%.9g var_pos=%.9g var_neg=%.9g var_abs_weighted=%.9g best_plus=%d rays=%d\n",refn,mu,vp,vn,vb,best,ray_budget)
    println("policy plus minus mean estimator_variance block_variance_se predicted_variance")
    for nplus in (0,8,12,13,14,15)
        vals=Float64[]; bvars=Float64[]
        for block in 1:blocks
            rng=Xoshiro(base+20000+1000*nplus+block); blockvals=zeros(reps)
            for i in 1:reps
                if nplus==0
                    total=0.0
                    for _ in 1:ray_budget;total+=draw_f(rng,0);end
                    blockvals[i]=total/ray_budget
                else
                    plus=0.0;minus=0.0
                    for _ in 1:nplus;plus+=draw_f(rng,1);end
                    for _ in 1:(ray_budget-nplus);minus+=draw_f(rng,2);end
                    blockvals[i]=POS_MASS*plus/nplus-NEG_MASS*minus/(ray_budget-nplus)
                end
            end
            append!(vals,blockvals);push!(bvars,var(blockvals))
        end
        pred=nplus==0 ? vb/ray_budget : predicted(nplus)
        @printf("%s %d %d %.9g %.9g %.9g %.9g\n",nplus==0 ? "abs_independent" : "signed_strata",nplus,nplus==0 ? 0 : ray_budget-nplus,mean(vals),var(vals),std(bvars)/sqrt(blocks),pred)
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_allocation()
end
