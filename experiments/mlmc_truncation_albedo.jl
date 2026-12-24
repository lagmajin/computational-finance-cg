# Paired truncation tails at two albedos in the same fixed-geometry box.
# OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_truncation_albedo.jl
using ComputationalFinanceCG, Random, Printf

function experiment()
    Lmax=160; levels=(10,20,40,80); rhos=(0.9,0.99); n=5_000_000
    scene=BoxScene(albedo=0.99,env=1.0)
    # Check that albedo does not alter path geometry in this specific sampler.
    for seed in 1:100, rho in rhos, L in levels
        a=Xoshiro(seed);b=Xoshiro(seed)
        d=path_values(scene,a,Lmax); idx=findfirst(!iszero,d)
        expected=isnothing(idx) || idx>L+1 ? 0.0 : rho^idx
        actual=plain_sample(BoxScene(albedo=rho,env=1.0),b,L)
        @assert isapprox(expected,actual,rtol=1e-12,atol=1e-15)
    end
    sums=zeros(length(rhos),length(levels)); squares=zeros(length(rhos),length(levels))
    hits=zeros(Int,length(levels)); cap_hits=0; rng=Xoshiro(9200000)
    for _ in 1:n
        d=path_values(scene,rng,Lmax);idx=findfirst(!iszero,d)
        if isnothing(idx)
            cap_hits+=1;continue
        end
        for (j,L) in enumerate(levels)
            if idx>L+1
                hits[j]+=1
                for (k,rho) in enumerate(rhos)
                    val=rho^idx
                    sums[k,j]+=val;squares[k,j]+=val^2
                end
            end
        end
    end
    # Separate one-sided failure budgets of 0.025 yield >=95% joint coverage
    # for one fixed L by the union bound. If cap events occur, use p<=1.
    pcap_upper=cap_hits==0 ? -expm1(log(0.025)/n) : 1.0
    @printf("n=%d Lmax=%d cap_events=%d cap_event_upper97_5=%.9g\n",n,Lmax,cap_hits,pcap_upper)
    println("rho L tail_hits mean se deterministic_bound cap_residual_upper97_5 combined_upper95")
    for (k,rho) in enumerate(rhos), (j,L) in enumerate(levels)
        m=sums[k,j]/n
        var=max((squares[k,j]-n*m^2)/(n-1),0.0)
        se=hits[j]>0 ? sqrt(var/n) : NaN
        bound=rho^(L+2)
        capbound=rho^(Lmax+2)*pcap_upper
        upper=min(bound,m+bound*sqrt(log(40)/(2*n))+capbound)
        @printf("%.2f %d %d %.9g %.9g %.9g %.9g %.9g\n",rho,L,hits[j],m,se,bound,capbound,upper)
    end
end
experiment()
