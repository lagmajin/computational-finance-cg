# Compare fixed pilot policies using real paths, counting bounces and time.
# Generate policy tables with mlmc_bounce_policy_tables.py first.
# JULIA_DEPOT_PATH=/workspace/.setup/depot: OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_bounce_policy_real.jl data/bounce_policy_tables data/mlmc_level_reference.csv 96
using ComputationalFinanceCG, Random, Statistics, Printf
include("mlmc_bounce_cost.jl")

function policies(dir)
    lines=readlines(joinpath(dir,"policies.csv"))
    @assert first(lines)=="level,cost,uniform,sqrt" && length(lines)==42
    rows=[split(line,',') for line in lines[2:end]]
    @assert all(parse(Int,rows[i][1])==i-1 for i in 1:41)
    c=[parse(Float64,row[2]) for row in rows]
    ns=[[parse(Int,row[j]) for row in rows] for j in (3,4)]
    @assert all(isfinite,c) && all(c.>0) && issorted(c)
    @assert all(sum(n)==82000 && all(n.>0) for n in ns)
    tables=Dict{Int,Vector{Float64}}()
    for n in unique(vcat(ns...))
        lines=readlines(joinpath(dir,"upper_$n.csv"))
        @assert first(lines)=="k,upper" && length(lines)==n+2
        fields=[split(lines[k+2],',') for k in 0:n]
        @assert all(length(fields[k+1])==2 && parse(Int,fields[k+1][1])==k for k in 0:n)
        u=[parse(Float64,fields[k+1][2]) for k in 0:n]
        @assert all(isfinite,u) && issorted(u) && u[end]==1
        @assert isapprox(u[1],-expm1(log(0.05/41)/n),rtol=1e-11)
        tables[n]=u
    end
    c,ns,tables
end

function run_trial(scene,c,ns,tables,id)
    L=40; eps=0.005; V=zeros(41); hops=0
    for l in 0:L
        n=ns[l+1]; rng=Xoshiro(41000000+id*100+l); k=0
        for _ in 1:n
            value,b=counted_delta(scene,rng,l); k+=!iszero(value); hops+=b
        end
        q=min(tables[n][k+1],0.5)
        V[l+1]=scene.albedo^(2*(l+1))*q*(1-q)
    end
    m=allocation(V,c,eps)
    @assert sum(V./m)<=eps^2/2*(1+1e-12)
    est=0.0
    for l in 0:L
        rng=Xoshiro(42000000+id*100+l); sumvalue=0.0
        for _ in 1:m[l+1]
            value,b=counted_delta(scene,rng,l); sumvalue+=value; hops+=b
        end
        est+=sumvalue/m[l+1]
    end
    (est,hops,sum(ns.*c)+sum(m.*c),sum(m),sqrt(sum(V./m)))
end

function main()
    @assert length(ARGS)==3
    dir,refpath,repstr=ARGS; reps=parse(Int,repstr); @assert reps>=2
    c,ns,tables=policies(dir)
    rows=readlines(refpath); refdata=[parse.(Float64,split(row,',')) for row in rows[2:end]]
    @assert length(refdata)==41 && all(refdata[i][1]==i-1 for i in 1:41)
    @assert all(row[3]==refdata[1][3] for row in refdata)
    p=[row[2]/row[3] for row in refdata]; w=0.99 .^ (1:41)
    ref=sum(w.*p); refse=sqrt(max(0,sum(w.^2 .*p)-ref^2)/refdata[1][3])
    scene=BoxScene(albedo=0.99,env=1.0)
    for j in 1:2; run_trial(scene,c,ns[j],tables,1); end
    results=zeros(reps,2,6)
    for i in 1:reps
        for j in (isodd(i) ? (1,2) : (2,1))
            elapsed=@elapsed value=run_trial(scene,c,ns[j],tables,2000+i)
            results[i,j,:].=(value...,elapsed)
        end
    end
    @printf("ref=%.9g ref_se=%.9g reps=%d target=%.9g\n",ref,refse,reps,0.005/sqrt(2))
    for j in 1:2
        error=results[:,j,1].-ref
        @printf("%s rmse=%.9g sd=%.9g actual_bounces=%.9g proxy_bounces=%.9g prod_samples=%.9g nominal=%.9g seconds=%.9g\n",j==1 ? "uniform" : "sqrt",sqrt(mean(abs2,error)),std(results[:,j,1]),mean(results[:,j,2]),mean(results[:,j,3]),mean(results[:,j,4]),mean(results[:,j,5]),mean(results[:,j,6]))
    end
    for (name,d) in (("bounces",results[:,2,2]-results[:,1,2]),("proxy",results[:,2,3]-results[:,1,3]),("seconds",results[:,2,6]-results[:,1,6]),("squarederr",(results[:,2,1].-ref).^2-(results[:,1,1].-ref).^2))
        @printf("paired_%s mean=%.9g se=%.9g\n",name,mean(d),std(d)/sqrt(reps))
    end
end
main()
