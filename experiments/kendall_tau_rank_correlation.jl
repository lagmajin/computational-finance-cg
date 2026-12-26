# julia --startup-file=no experiments/kendall_tau_rank_correlation.jl
# Kendall τ-a 順位相関 exact core (ランク統計・コピュラ/順序統計)。
# 2 つの順位 x,y (同順位なし) の全ペア i<j で (x_i-x_j)(y_i-y_j)>0 を concordant、
# <0 を discordant とし、τ=(C-D)/C(n,2)。x を昇順 1..n とすれば y の増加ペア数 C と
# 転倒数 D で計算できる (τ=1-2*inv/C(n,2))。
# gaussian_copula_spearman (Spearman ρ) と並ぶランク相関で、frechet_copula_bounds
# (concordance 順序)、fisher_z_correlation_ci / cauchy_schwarz_covariance (線形相関)、
# order_statistics_spacings / quantile_pairing (順位・分位)、selection_bias_fdr (ランク選択) と接続。
using Test, Printf

function kendall_tau(y)
    n = length(y)
    C = 0
    D = 0
    for i in 1:n, j in (i+1):n
        if y[i] < y[j]
            C += 1
        else
            D += 1
        end
    end
    pairs = div(n*(n-1), 2)   # binom(n,2), 整数除算 (n(n-1) は偶数)
    return (C - D)//pairs
end

@testset "Kendall tau-a: concordant/discordant rank correlation" begin
    # 基本: 完全一致 1、完全逆順 -1、部分転倒。
    @test kendall_tau([1,2,3]) == 1
    @test kendall_tau([3,2,1]) == -1
    @test kendall_tau([1,3,2]) == 1//3
    @test kendall_tau([2,1,3]) == 1//3
    @test kendall_tau([2,3,1]) == -1//3
    @test kendall_tau([3,1,2]) == -1//3
    @test kendall_tau([1,2]) == 1
    @test kendall_tau([2,1]) == -1

    # S3 の全 6 置換: τ∈[-1,1]、全置換の平均 0 (ランダム順位の対称性)、逆順で符号反転。
    perms = [[1,2,3],[1,3,2],[2,1,3],[2,3,1],[3,1,2],[3,2,1]]
    taus = [kendall_tau(p) for p in perms]
    @test all(t -> -1 <= t <= 1, taus)
    @test sum(taus) == 0
    for p in perms
        @test kendall_tau(reverse(p)) == -kendall_tau(p)
    end

    # n=4 の端点。
    @test kendall_tau([1,2,3,4]) == 1
    @test kendall_tau([4,3,2,1]) == -1

    @printf("Kendall tau: identity=1, reverse=-1, [1,3,2]=%s; S3 over 6 perms sum=0, reverse symmetry tau(reverse)=-tau, range [-1,1]\n",
            string(kendall_tau([1,3,2])))
end
