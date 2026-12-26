# julia --startup-file=no experiments/neyman_pearson_lemma.jl
# Neyman-Pearson の補題 (最強力検定) exact core。
# 単純帰無 H0 と単純対立 H1、確率 p0[x], p1[x]。尤度比 LR[x]=p1[x]/p0[x]。
# サイズ α=P0(棄却) のもとで検出力 P1(棄却) を最大にする棄却域は LR の大きい順 (NP 領域)。
# 小さい離散モデルで全棄却域 (2^3=8) を列挙し、LR 順 prefix が力のフロンティアになることを検証。
# sprt_sequential_pilot (逐次 LR)・eprocess (anytime)・chernoff_kl (境界)・zero_variance_is /
# rn_derivative_is (LR 測度変換)・selection_bias_fdr と接続。neyman_optimal_allocation は標本配分側。
using Test, Printf

@testset "Neyman-Pearson: LR-ordered region maximizes power at fixed size" begin
    # 3 結果 a,b,c の H0/H1 確率。H1 は b を好む。
    p0 = [1//2, 1//4, 1//4]
    p1 = [1//4, 1//2, 1//4]
    @test sum(p0) == 1
    @test sum(p1) == 1

    lr = [p1[i]/p0[i] for i in 1:3]   # a:1/2, b:2, c:1
    @test lr[2] > lr[3] > lr[1]       # b > c > a

    # 全 8 棄却域を列挙 (mask bit i = 結果 i を棄却)。
    regions = []
    for mask in 0:7
        sz = 0//1; pw = 0//1
        for i in 1:3
            if (mask >> (i-1)) & 1 == 1
                sz += p0[i]
                pw += p1[i]
            end
        end
        push!(regions, (mask, sz, pw))
    end

    # α=1/4: LR 最高の b だけ棄却 (mask 010) が NP 領域。サイズ 1/4・力 1/2 で、
    # サイズ≤1/4 の他域 (c のみ 1/4 など) の力 1/4 を上回り最大。
    α1 = 1//4
    feas1 = [pw for (m, sz, pw) in regions if sz <= α1]
    @test maximum(feas1) == 1//2
    @test p0[2] == 1//4 && p1[2] == 1//2

    # α=1/2: LR 順 b,c を棄却 (mask 110) が NP 領域。サイズ 1/2・力 3/4 で最大。
    α2 = 1//2
    feas2 = [pw for (m, sz, pw) in regions if sz <= α2]
    @test maximum(feas2) == 3//4
    @test p0[2] + p0[3] == 1//2
    @test p1[2] + p1[3] == 3//4

    # NP 領域 {b} と {b,c} は LR 降順の prefix (b の後に c)。
    @test lr[2] >= lr[3]
    @test lr[3] >= lr[1]

    @printf("Neyman-Pearson: LR a=%s b=%s c=%s; alpha=1/4 MP region {b} power=1/2; alpha=1/2 {b,c} power=3/4; LR-ordered prefix is most powerful\n",
            string(lr[1]), string(lr[2]), string(lr[3]))
end
