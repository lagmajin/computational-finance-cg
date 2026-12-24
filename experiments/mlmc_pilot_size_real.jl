# Fixed pilot sizes in actual BoxScene samples; elapsed time includes pilot and production.
# Generate CP tables in a directory supplied as ARGS[1], and supply reference CSV as ARGS[2].
# JULIA_DEPOT_PATH=/workspace/.setup/depot: OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_pilot_size_real.jl /workspace/.setup/mlmc_pilot_sizes data/mlmc_level_reference.csv 96
using ComputationalFinanceCG, Random, Statistics, Printf
include("mlmc_full_pilot_compare.jl")

function readtable(path, n)
    rows = readlines(path)
    @assert first(rows) == "k,upper" && length(rows) == n + 2
    fields = [split(rows[k+2], ',') for k in 0:n]
    @assert all(length(fields[k+1]) == 2 && parse(Int, fields[k+1][1]) == k for k in 0:n)
    u = [parse(Float64, fields[k+1][2]) for k in 0:n]
    @assert all(isfinite, u) && issorted(u) && u[end] == 1
    @assert isapprox(u[1], -expm1(log(0.05/41)/n), rtol=1e-11)
    u
end

function fixedtrial(scene, n, table, id)
    L=40; eps=0.005; c=Float64.(1:L+1); v=zeros(L+1)
    for l in 0:L
        rng=Xoshiro(31000000 + id*100 + l)
        k=sum(!iszero(delta_sample(scene,rng,l)) for _ in 1:n)
        q=min(table[k+1],0.5)
        v[l+1]=scene.albedo^(2*(l+1))*q*(1-q)
    end
    m=allocation(v,c,eps)
    @assert sum(v./m) <= eps^2/2*(1+1e-12)
    est=0.0
    for l in 0:L
        rng=Xoshiro(32000000 + id*100 + l)
        est+=sum(delta_sample(scene,rng,l) for _ in 1:m[l+1])/m[l+1]
    end
    return (est,n*sum(c)+sum(m.*c),sum(m),sqrt(sum(v./m)))
end

function main()
    @assert length(ARGS)==3
    dir, reference, repstring=ARGS; reps=parse(Int,repstring); @assert reps>=2
    sizes=(2000,4000,8000); tables=[readtable(joinpath(dir,"upper_$n.csv"),n) for n in sizes]
    rows=readlines(reference); data=[parse.(Float64,split(row,',')) for row in rows[2:end]]
    @assert length(data)==41 && all(data[i][1]==i-1 for i in 1:41)
    @assert all(row[3]==data[1][3] for row in data)
    p=[r[2]/r[3] for r in data]; w=0.99 .^ (1:41)
    ref=sum(w.*p); refse=sqrt(max(0,sum(w.^2 .*p)-ref^2)/data[1][3])
    scene=BoxScene(albedo=0.99,env=1.0)
    for j in 1:3; fixedtrial(scene,sizes[j],tables[j],1); end # compile before timing
    results=zeros(reps,3,5)
    for i in 1:reps
        for offset in 0:2
            j=mod(i+offset-1,3)+1
            elapsed=@elapsed values=fixedtrial(scene,sizes[j],tables[j],1000+i)
            results[i,j,:].=(values...,elapsed)
        end
    end
    @printf("ref_n=%.0f ref=%.9g ref_se=%.9g reps=%d target=%.9g\n",data[1][3],ref,refse,reps,0.005/sqrt(2))
    for j in 1:3
        err=results[:,j,1].-ref
        @printf("n=%d rmse=%.9g sd=%.9g cost=%.9g samples=%.9g nominal=%.9g seconds=%.9g\n",sizes[j],sqrt(mean(abs2,err)),std(results[:,j,1]),mean(results[:,j,2]),mean(results[:,j,3]),mean(results[:,j,4]),mean(results[:,j,5]))
    end
    for j in (1,3)
        dt=results[:,j,5].-results[:,2,5]
        de=(results[:,j,1].-ref).^2 .- (results[:,2,1].-ref).^2
        @printf("n=%d minus_4000 seconds_diff=%.9g seconds_se=%.9g squarederr_diff=%.9g squarederr_se=%.9g\n",sizes[j],mean(dt),std(dt)/sqrt(reps),mean(de),std(de)/sqrt(reps))
    end
end
main()
