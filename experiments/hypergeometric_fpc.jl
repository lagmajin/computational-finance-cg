# julia --startup-file=no experiments/hypergeometric_fpc.jl
# 非復元サンプリングの超幾何分散と有限母集団修正 FPC の exact core。
# 母集団 N、成功 K (p=K/N)、非復元 n 個:
#   E[X]=n p,   Var(X)=n p(1-p) (N-n)/(N-1)。
# 復元 (二項) 分散 n p(1-p) に対し FPC=(N-n)/(N-1) だけ減る。
# 非復元 subsampling (subsampling_ci.jl, subsampling_s2.jl, subsampling_validity.jl) と
# 重なり/衝突 (camera_pair_roulette.jl, difference_overlap.jl, history_overlap.jl) の
# 有限母集団・非復元版の分散基準。
using Test, Printf

function hypergeom_pmf(k, N, K, n)
    # C(K,k) C(N-K,n-k) / C(N,n); k は 0..min(n,K), N-K 側も n-k が範囲内。
    return binomial(K, k) * binomial(N-K, n-k) // binomial(N, n)
end

fpc(N, n) = (N - n) // (N - 1)
hypergeom_var_formula(N, K, n) = n*(K//N)*(1 - K//N) * fpc(N, n)

@testset "Hypergeometric: without-replacement variance and finite-pop correction" begin
    # N=8, K=4 (p=1/2), n=2 非復元。
    N, K, n = 8, 4, 2
    p = K//N
    @test p == 1//2

    # 超幾何 pmf: P(X=0,1,2) = 6/28, 16/28, 6/28。
    pmf = [hypergeom_pmf(k, N, K, n) for k in 0:2]
    @test pmf == [3//14, 4//7, 3//14]
    @test sum(pmf) == 1

    # 分布モーメント: E[X]=1, Var=3/7。
    ex = sum(k*pmf[k+1] for k in 0:2)
    ex2 = sum(k^2*pmf[k+1] for k in 0:2)
    @test ex == 1
    @test ex2 == 10//7
    @test ex2 - ex^2 == 3//7

    # 公式と一致。
    @test n*p == 1
    @test hypergeom_var_formula(N, K, n) == 3//7
    binom_var = n*p*(1-p)
    @test binom_var == 1//2
    @test binom_var * fpc(N, n) == 3//7
    @test fpc(N, n) == 6//7
    @test hypergeom_var_formula(N, K, n) < binom_var   # 非復元は復元より分散小

    # FPC の端点: n=N (全数調査) で 0 (分散 0)、n=1 で 1 (復元と同じ)。
    @test fpc(N, N) == 0
    @test fpc(N, 1) == 1

    # 非復元 subsampling が母集団の大きな割合を取るほど iid より誤差が小さい。
    @test fpc(100, 50) < fpc(100, 5)
    @test fpc(100, 5) < 1

    @printf("Hypergeometric: N=%s K=%s n=%s pmf=(%s,%s,%s); E=%s Var=%s = binom %s * FPC %s; without-replacement reduces variance\n",
            N, K, n, string(pmf[1]), string(pmf[2]), string(pmf[3]),
            string(ex), string(hypergeom_var_formula(N,K,n)),
            string(binom_var), string(fpc(N,n)))
end
