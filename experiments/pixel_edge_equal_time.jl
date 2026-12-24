# Independent time calibration, then fixed-count estimates and finite reference.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_edge_equal_time.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_edge_timing.jl")

function reference(center,width,L,n,seed)
    rng=Xoshiro(seed); s=0.0; s2=0.0
    for _ in 1:n
        x=center+width*(2rand(rng)-1)
        v=pixelvalue(x,rand(rng,UInt64),L)
        s+=v; s2+=v*v
    end
    mu=s/n; variance=(s2-n*mu^2)/(n-1)
    mu,sqrt(variance/n)
end

function main_equal()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 71000000 : parse(Int,only(ARGS))
    width=0.08; L=10; calibrations=12; caln=10000; reps=96; target=0.02; refn=2000000
    for method in 1:3; fillpairs!(zeros(1000),0.1,width,L,1,method); end
    for center in (0.0,0.1)
        ref,refse=reference(center,width,L,refn,base+10000+round(Int,center*100))
        cal=zeros(calibrations,3); buffer=zeros(caln)
        for b in 1:calibrations
            for o in 0:2
                method=mod(b+o-1,3)+1
                cal[b,method]=@elapsed fillpairs!(buffer,center,width,L,base+20000+b*100+round(Int,center*100),method)
            end
        end
        per=vec(mean(cal,dims=1))./caln
        ns=clamp.(round.(Int,target./per),100,100000)
        data=[zeros(n) for n in ns]; est=zeros(reps,3); elapsed=zeros(reps,3)
        for rep in 1:reps
            for o in 0:2
                method=mod(rep+o-1,3)+1
                seed=base+30000+rep*100+round(Int,center*100)
                elapsed[rep,method]=@elapsed fillpairs!(data[method],center,width,L,seed,method)
                est[rep,method]=mean(data[method])
            end
        end
        @printf("center=%.2f ref_n=%d ref=%.9g ref_se=%.9g cal_blocks=%d target_s=%.5f reps=%d\n",center,refn,ref,refse,calibrations,target,reps)
        for method in 1:3
            err=est[:,method].-ref
            @printf("%s pairs=%d rmse=%.9g sd=%.9g mean_s=%.9g time_se=%.9g\n",("independent","mirror_independent","mirror_shared")[method],ns[method],sqrt(mean(abs2,err)),std(est[:,method]),mean(elapsed[:,method]),std(elapsed[:,method])/sqrt(reps))
        end
        for method in 2:3
            d=(est[:,method].-ref).^2 .- (est[:,1].-ref).^2
            dt=elapsed[:,method].-elapsed[:,1]
            @printf("paired_%d sqerr_diff=%.9g sqerr_se=%.9g time_diff=%.9g time_se=%.9g\n",method,mean(d),std(d)/sqrt(reps),mean(dt),std(dt)/sqrt(reps))
        end
    end
end
main_equal()
