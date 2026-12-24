# Fixed-count signed-filter estimates calibrated to a near-equal CPU time.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/pixel_signed_equal_time.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("pixel_signed_timing.jl")

function main_equal()
    @assert length(ARGS)<=1
    base=isempty(ARGS) ? 291000000 : parse(Int,only(ARGS))
    refn=1000000; calblocks=12; caln=10000; reps=96; target=0.02
    for j in 1:3;fill_signed!(zeros(1000),1,j);end
    reference_data=zeros(refn);fill_signed!(reference_data,base+1000,1)
    ref=mean(reference_data);refse=std(reference_data)/sqrt(refn)
    cal=zeros(calblocks,3); buffer=zeros(caln)
    for b in 1:calblocks
        for offset in 0:2
            j=mod(b+offset-1,3)+1
            cal[b,j]=@elapsed fill_signed!(buffer,base+10000+b,j)
        end
    end
    per=vec(mean(cal,dims=1))./caln
    ns=clamp.(round.(Int,target./per),100,100000)
    data=[zeros(n) for n in ns]; est=zeros(reps,3); elapsed=zeros(reps,3)
    for rep in 1:reps
        for offset in 0:2
            j=mod(rep+offset-1,3)+1
            elapsed[rep,j]=@elapsed fill_signed!(data[j],base+20000+rep,j)
            est[rep,j]=mean(data[j])
        end
    end
    @printf("reference_pairs=%d ref=%.9g ref_se=%.9g cal_blocks=%d target_s=%.6f trials=%d\n",refn,ref,refse,calblocks,target,reps)
    for j in 1:3
        err=est[:,j].-ref
        @printf("%s pairs=%d rmse=%.9g sd=%.9g mean_s=%.9g time_se=%.9g\n",("independent","mirror","signed_strata")[j],ns[j],sqrt(mean(abs2,err)),std(est[:,j]),mean(elapsed[:,j]),std(elapsed[:,j])/sqrt(reps))
    end
    for j in 2:3
        d=(est[:,j].-ref).^2 .- (est[:,1].-ref).^2
        dt=elapsed[:,j].-elapsed[:,1]
        @printf("paired_%d sqerr_diff=%.9g sqerr_se=%.9g time_diff=%.9g time_se=%.9g\n",j,mean(d),std(d)/sqrt(reps),mean(dt),std(dt)/sqrt(reps))
    end
end
main_equal()
