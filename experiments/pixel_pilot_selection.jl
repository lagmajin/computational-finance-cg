# Pilot choice between independent and centrally mirrored 2D camera samples.
# Uses held-out variance estimates; production variance is calculated, not simulated.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_pilot_selection.jl
using ComputationalFinanceCG, Random, Statistics, Printf

function sampleval(x,y,center,seed)
    scene=BoxScene(0.8,1.0,(0.0,0.0,0.9),(1.0,0.4*x,center+0.08*y))
    plain_sample(scene,Xoshiro(seed),10)
end

function samplepair(rng,center)
    x=2rand(rng)-1; y=2rand(rng)-1; u=2rand(rng)-1; v=2rand(rng)-1
    a=rand(rng,UInt64); b=rand(rng,UInt64)
    first=sampleval(x,y,center,a)
    independent=(first+sampleval(u,v,center,b))/2
    mirrored=(first+sampleval(-x,-y,center,b))/2
    return independent,mirrored
end

function reference(center,n,seed)
    rng=Xoshiro(seed); sums=zeros(2); squares=zeros(2)
    for _ in 1:n
        a,b=samplepair(rng,center)
        sums[1]+=a;sums[2]+=b;squares[1]+=a*a;squares[2]+=b*b
    end
    means=sums./n
    vars=(squares.-n.*means.^2)./(n-1)
    @assert all(vars.>0)
    means,vars
end

function main()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 121000000 : parse(Int,only(ARGS))
    refn=500000; reps=2000; budget=2000
    println("reference_pairs=500000 selection_pilots=2000 total_primary_rays=2000")
    println("center pilot_pairs production_pairs mirror_selected reference_ind_var reference_mirror_var conditional_rmse risk_ratio_to_ind")
    for center in (0.0,0.05,0.1)
        means,vars=reference(center,refn,base+10000+round(Int,center*100))
        @printf("reference_means center=%.2f independent=%.9g mirror=%.9g\n",center,means[1],means[2])
        for k in (10,30,100,300)
            production=(budget-3k)÷2
            @assert production>0 && 3k+2production<=budget
            chosen=0; risk=0.0
            for rep in 1:reps
                rng=Xoshiro(base+20000+round(Int,center*100)+k*10000+rep)
                ind=zeros(k);mirror=zeros(k)
                for i in 1:k
                    ind[i],mirror[i]=samplepair(rng,center)
                end
                j=var(mirror)<var(ind) ? 2 : 1
                chosen+=j==2; risk+=vars[j]/production
            end
            avg=risk/reps; baseline=vars[1]/(budget÷2)
            @printf("%.2f %d %d %.6f %.9g %.9g %.9g %.6f\n",center,k,production,chosen/reps,vars[1],vars[2],sqrt(avg),avg/baseline)
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main()
end
