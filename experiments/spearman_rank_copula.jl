# julia --startup-file=no experiments/spearman_rank_copula.jl
# 金融のコピュラ/ランク依存の基本: Spearman 順位相関と
# comonotonic (完全単調) / countermonotonic (完全反対単調) 依存。
# repo の分位/逆 CDF 対偶 (quantile_pairing, symmetry_pairs) の依存尺度版。
# 同順位なし: rho = 1 - 6 sum d^2 / (n (n^2 - 1)), d_i = i - Y_i。
using Test, Printf

function spearman(n, Y)
    s = sum((i - Y[i])^2 for i in 1:n)
    return 1 - 6*s / (n*(n^2 - 1))
end

@testset "Spearman rank correlation and extremal dependence" begin
    n = 3
    # comonotonic: 同じ順位 d=0 -> rho=1。
    same = (1, 2, 3)
    @test spearman(n, same) == 1
    # countermonotonic: 逆順位 (3,2,1), d=(-2,0,2), sum d2=8 -> rho=-1。
    rev = (3, 2, 1)
    @test spearman(n, rev) == -1
    # 中間の順列 (2,3,1): d=(-1,-1,2), sum d2=6 -> 1 - 36/24 = -1/2。
    mid = (2, 3, 1)
    @test spearman(n, mid) == -1//2

    # n=4 でも両端は ±1 (node が全 24 順列で平均 0 を確認)。
    @test spearman(4, (1,2,3,4)) == 1
    @test spearman(4, (4,3,2,1)) == -1

    # 対偶/ランクペアの効率 1/(1+rho): rho=-1 でゼロ分散・無限大、rho=1 で 1/2。
    @test 1.0/(1.0 + (-1.0)) == Inf
    @test 1/(1 + 1) == 1//2

    @printf("Spearman n=3: comonotonic=1, countermonotonic=-1, (2,3,1)=%s\n",
            string(spearman(n, mid)))
end
