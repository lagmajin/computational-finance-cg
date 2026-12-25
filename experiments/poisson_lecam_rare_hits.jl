# julia --startup-file=no experiments/poisson_lecam_rare_hits.jl
# Poisson 近似 / Le Cam の誤差上界（レアイベント hit 数）の exact/numeric core。
# 金融のレアイベント（デフォルト件数・ジャンプ到着）近似と同じ構造で、CG の深い MLMC
# レベルのヒット数を「n 本中 k hit の二項」を Poisson(λ=np) で近似する精度を定量化する。
# tail_risk_floor.jl は miss 確率 (1-p)^n を直接扱ったが、Poisson 近似は e^{-λ} と
# 「0/1/2 hit の分布全体」を与える。Le Cam はその近似誤差を 2*n*p^2 で抑える。
using Test, Printf

function logbinom(n, k)
    k < 0 || k > n && return -Inf
    k = min(k, n - k)
    s = 0.0
    for i in 1:k
        s += log((n - k + i) / i)
    end
    return s
end

function binom_pmf(n, k, p)
    # log-domain to avoid binomial(n,k) overflow for large n.
    k < 0 || k > n && return 0.0
    logp = logbinom(n, k) + k * log(p) + (n - k) * log1p(-p)
    return exp(logp)
end
function logfactorial(k)
    s = 0.0
    for i in 2:k
        s += log(i)
    end
    return s
end

function poisson_pmf(lambda, k)
    k < 0 && return 0.0
    if k == 0
        return exp(-lambda)
    end
    logp = -lambda + k * log(lambda) - logfactorial(k)
    return exp(logp)
end

# Le Cam (iid case): d_TV(Bin(n,p), Poisson(np)) <= n*p^2 = lambda*p。
# （より弱い古典形 2*n*p^2 もあるが iid では n*p^2 で十分。ここでは両方確認）
lecam_tv_bound(lambda, p) = lambda * p
lecam_tv_bound_classic(lambda, p) = 2 * lambda * p

function tv_distance_binom_poisson(n, p, kmax)
    lambda = n * p
    # TV = (1/2) * sum_k |P_bin(k)-P_pois(k)| + tail mass difference/2
    s = 0.0
    mass_bin = 0.0
    mass_pois = 0.0
    for k in 0:kmax
        pb = binom_pmf(n, k, p)
        pp = poisson_pmf(lambda, k)
        s += abs(pb - pp)
        mass_bin += pb
        mass_pois += pp
    end
    # residual tail (k > kmax): add remaining mass difference safely
    # both tails small when kmax large; include them
    s += abs((1 - mass_bin) - (1 - mass_pois)) # conservative tail lump
    return 0.5 * s
end

@testset "Poisson / Le Cam approximation for rare hits" begin
    # 1) tail_risk_floor のケース: p=5.4e-5, n=2000, lambda=0.108。
    p = 5.4e-5
    n = 2000
    lambda = n * p
    @test isapprox(lambda, 0.108; atol=1e-12)

    # miss 確率: exact (1-p)^n vs Poisson e^{-lambda}
    miss_exact = (1 - p)^n
    miss_pois = exp(-lambda)
    @test isapprox(miss_exact, 0.897643; atol=5e-5)
    @test isapprox(miss_pois, 0.897627; atol=5e-5)
    @test abs(miss_exact - miss_pois) < 2e-5

    # 0,1,2 hit の分布
    for k in 0:4
        pb = binom_pmf(n, k, p)
        pp = poisson_pmf(lambda, k)
        @test abs(pb - pp) < 1e-4
    end
    @test isapprox(binom_pmf(n, 0, p), miss_exact; atol=1e-12)

    # 2) Le Cam bound が実際の TV を上から抑える。
    tv = tv_distance_binom_poisson(n, p, 20)
    bound = lecam_tv_bound(lambda, p)
    bound_classic = lecam_tv_bound_classic(lambda, p)
    @test tv <= bound + 1e-12
    @test tv <= bound_classic + 1e-12
    @test isapprox(bound, n * p^2; atol=1e-15)
    @test isapprox(bound, 5.832e-6; atol=1e-8)
    @test tv < 1e-5

    # 3) p が大きくなると近似は悪化（bound も大きくなる）。
    cases = [(100, 0.001), (1000, 0.001), (100, 0.05), (100, 0.2)]
    tvs = Float64[]
    bounds = Float64[]
    for (nn, pp) in cases
        lam = nn * pp
        tvc = tv_distance_binom_poisson(nn, pp, nn)
        bc = lecam_tv_bound(lam, pp)
        push!(tvs, tvc)
        push!(bounds, bc)
        @test tvc <= bc + 1e-10
    end
    # 同じ lambda=0.1 でも p が小さい方が TV が小さい
    tv_p_small = tv_distance_binom_poisson(1000, 0.0001, 20) # lambda=0.1
    tv_p_large = tv_distance_binom_poisson(10, 0.01, 20)     # lambda=0.1
    @test tv_p_small < tv_p_large
    @test tv_p_small <= lecam_tv_bound(0.1, 0.0001) + 1e-12

    # 4) lambda 一定で n→∞, p→0 なら Binomial → Poisson（誤差は lambda*p=lambda^2/n → 0）。
    for nn in (100, 1000, 10000)
        pp = 0.1 / nn
        tvc = tv_distance_binom_poisson(nn, pp, 30)
        @test tvc <= lecam_tv_bound(0.1, pp) + 1e-12
    end
    tv_100 = tv_distance_binom_poisson(100, 0.001, 30)
    tv_10000 = tv_distance_binom_poisson(10000, 0.00001, 30)
    @test tv_10000 < tv_100

    # 5) floor 設計への接続: miss <= alpha の Poisson 近似は n >= -log(alpha)/p。
    #    exact は n >= log(alpha)/log(1-p)。差は小 p で O(p)。
    alpha = 0.05
    n_exact = ceil(Int, log(alpha) / log(1 - p))
    n_pois = ceil(Int, -log(alpha) / p)
    @test n_exact == 55476
    @test abs(n_exact - n_pois) <= 2 # ほぼ一致（p が小さい）

    @printf("Poisson/Le Cam: p=%.2e n=%d lambda=%.4f miss exact=%.6f pois=%.6f |diff|=%.2e; TV=%.3e <= n*p^2=%.3e; floor exact=%d pois=%d; TV(lambda=0.1,p=1e-4)=%.3e < TV(lambda=0.1,p=1e-2)=%.3e\n",
            p, n, lambda, miss_exact, miss_pois, abs(miss_exact - miss_pois),
            tv, bound, n_exact, n_pois, tv_p_small, tv_p_large)
end
