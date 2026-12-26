# julia --startup-file=no experiments/order_statistics_spacings.jl
# 一様順序統計量とスペーシング exact core。
# n 個の iid Uniform(0,1) の順序統計量 U_(1)<=...<=U_(n)。
#   U_(k) ~ Beta(k, n+1-k),  E[U_(k)] = k/(n+1),
#   Var(U_(k)) = k(n+1-k) / ((n+1)^2 (n+2))。
# 間隙 G_1=U_(1), G_i=U_(i)-U_(i-1) (i=2..n), G_{n+1}=1-U_(n) の n+1 個は
# Dirichlet(1,...,1) (一様シンプレックス) で、E[G_i]=1/(n+1), ΣG_i=1。
# 範囲 E[U_(n)-U_(1)] = (n-1)/(n+1)。対称性 E[U_(k)]+E[U_(n+1-k)]=1, Var も対称。
# auction_revenue_equivalence (入札額の順序統計量)、gaussian_copula/quantile_pairing
# (一様周辺・分位)、qmc_discrepancy/stratified (均等な間隔)、reservoir/hypergeometric、
# exponential_race (正規化 Exp は Dirichlet(1) で勝者確率 λ_i/Σλ)、VaR/ES・テールフロアと接続。
using Test, Printf

os_mean(n, k) = k//(n+1)
os_var(n, k) = (k*(n+1-k)) // ((n+1)^2*(n+2))
range_mean(n) = (n-1)//(n+1)
spacing_mean(n) = 1//(n+1)   # n+1 個の間隙の平均 (Dirichlet(1,...,1))

@testset "Uniform order statistics and spacings: exact Beta/Dirichlet moments" begin
    # n=2: min/max, 分散, 範囲, 3 間隙。
    @test os_mean(2,1) == 1//3
    @test os_mean(2,2) == 2//3
    @test os_var(2,1) == 1//18
    @test os_var(2,2) == 1//18
    @test range_mean(2) == 1//3
    @test os_mean(2,2) - os_mean(2,1) == range_mean(2)
    @test spacing_mean(2) == 1//3

    # n=3: 平均 1/4,1/2,3/4; 中央分散 1/20; 範囲 1/2; 4 間隙 each 1/4。
    @test [os_mean(3,k) for k in 1:3] == [1//4, 1//2, 3//4]
    @test os_var(3,1) == 3//80
    @test os_var(3,2) == 1//20
    @test os_var(3,3) == 3//80
    @test range_mean(3) == 1//2
    @test os_mean(3,3) - os_mean(3,1) == 1//2
    @test spacing_mean(3) == 1//4

    # n=4: 平均 k/5, 範囲 3/5, k=2 分散 1/25, 分散対称; 5 間隙 each 1/5。
    @test [os_mean(4,k) for k in 1:4] == [1//5, 2//5, 3//5, 4//5]
    @test range_mean(4) == 3//5
    @test os_var(4,2) == 1//25
    @test os_var(4,1) == os_var(4,4)
    @test spacing_mean(4) == 1//5

    # 一般恒等式 (n=2..4, 全 k): 累積間隙・反射対称・間隙和。
    for n in 2:4
        for k in 1:n
            @test 0 < os_mean(n,k) < 1
            @test os_mean(n,k) == k*spacing_mean(n)
            @test os_mean(n,k) + os_mean(n,n+1-k) == 1
            @test os_var(n,k) == os_var(n,n+1-k)
        end
        @test (n+1)*spacing_mean(n) == 1
        @test os_mean(n,n) - os_mean(n,1) == range_mean(n)
        @test 0 < range_mean(n) < 1
    end

    @printf("Order stats n=3: means %s,%s,%s; E[range]=%s; n+1=%s spacings each %s; E[U_(k)]=k/(n+1), Var=k(n+1-k)/((n+1)^2(n+2)); reflection symmetry, Dirichlet(1,...,1) gaps\n",
            string(os_mean(3,1)), string(os_mean(3,2)), string(os_mean(3,3)),
            string(range_mean(3)), string(4), string(spacing_mean(3)))
end
