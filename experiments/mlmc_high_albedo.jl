# Independent high-albedo rerun of the finite-level MLMC pilot comparison.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_high_albedo.jl
using ComputationalFinanceCG, Random, Statistics, Printf
include("mlmc_full_pilot_compare.jl")

function high_albedo_main()
    scene=BoxScene(albedo=0.99,env=1.0);L=40;eps=0.005;pilot=2000
    reps=isempty(ARGS) ? 200 : parse(Int,only(ARGS))
    rng=Xoshiro(15900000);nref=2_000_000
    ref,vr=level_stats(() -> plain_sample(scene,rng,L),nref);refse=sqrt(vr/nref)
    # Independent estimate from mlmc_truncation_albedo.jl; uncertainty reported separately.
    tail=0.000175885865
    rows=Matrix{Float64}(undef,reps,9)
    for i in 1:reps
        rows[i,:].=trial(scene,L,eps,pilot,200+i)
    end
    @printf("reference L=%d n=%d mean=%.9g se=%.9g tail_est=%.9g target=%.9g reps=%d\n",L,nref,ref,refse,tail,eps/sqrt(2),reps)
    for (name,e,n,c,m) in (("plugin",1,3,5,8),("zero_upper",2,4,6,9))
        err=rows[:,e].-ref; errinf=rows[:,e].-(ref+tail)
        @printf("%s finite_rmse=%.9g infinite_proxy_rmse=%.9g sd=%.9g mean_error=%.9g nominal=%.9g cost=%.9g prod_samples=%.9g abs_err_gt_2nom=%d\n",name,sqrt(mean(abs2,err)),sqrt(mean(abs2,errinf)),std(rows[:,e]),mean(err),mean(rows[:,n]),mean(rows[:,c]),mean(rows[:,m]),count(abs.(err).>2 .* rows[:,n]))
    end
    for i in 1:reps
        if abs(rows[i,1]-ref)>0.05 || abs(rows[i,2]-ref)>0.05
            @printf("outlier id=%d plugin=%.9g upper=%.9g zeros=%.0f\n",200+i,rows[i,1],rows[i,2],rows[i,7])
        end
    end
    sqdiff=(rows[:,2].-ref).^2 .- (rows[:,1].-ref).^2
    @printf("paired_squared_error_diff mean=%.9g se=%.9g\n",mean(sqdiff),std(sqdiff)/sqrt(reps))
    @printf("pilot_zero_levels mean=%.6g min=%.0f max=%.0f\n",mean(rows[:,7]),minimum(rows[:,7]),maximum(rows[:,7]))
end
high_albedo_main()
