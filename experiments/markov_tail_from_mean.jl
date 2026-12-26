# julia --startup-file=no experiments/markov_tail_from_mean.jl
# Markov 不等式の exact core: 非負量の tail を「平均だけ」で上から抑える。
# 金融の損失上限・在庫/エクスポージャ上限と同じ構造で、CG の firefly 寄与や
# 深レベル hit 指標（非負）が「平均は小さいが裾がある」状況での最低限の保証を与える。
# Cantelli/Paley-Zygmund/Bernstein が 2次モーメントや有界性を使うのに対し、
# Markov は平均のみ（最弱仮定）で、逆に緩い。基準線として重要。
using Test, Printf

markov_bound(meanX, a) = meanX / a

expectation(z, p) = sum(p[i] * z[i] for i in eachindex(z))
prob_ge(z, p, a) = sum((z[i] >= a ? p[i] : 0.0) for i in eachindex(z))

@testset "Markov inequality tail bound from mean only" begin
    # 1) firefly: 99% が 0, 1% が 100。mean=1。
    z = [0.0, 100.0]
    p = [0.99, 0.01]
    mu = expectation(z, p)
    @test isapprox(mu, 1.0; atol=1e-12)

    for a in [1.0, 2.0, 10.0, 50.0, 100.0, 150.0]
        actual = prob_ge(z, p, a)
        b = markov_bound(mu, a)
        @test actual <= b + 1e-12
    end
    # 等号ケース: a=100 で P(Z>=100)=0.01 == 1/100。
    @test isapprox(prob_ge(z, p, 100.0), markov_bound(mu, 100.0); atol=1e-12)
    # a=50 では 0.01 <= 0.02（緩いが正しい）
    @test isapprox(prob_ge(z, p, 50.0), 0.01; atol=1e-12)
    @test isapprox(markov_bound(mu, 50.0), 0.02; atol=1e-12)

    # 2) 平坦な非負分布でも成立
    z2 = [0.0, 1.0, 2.0, 3.0]
    p2 = fill(0.25, 4)
    mu2 = expectation(z2, p2)
    @test isapprox(mu2, 1.5; atol=1e-12)
    for a in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
        @test prob_ge(z2, p2, a) <= markov_bound(mu2, a) + 1e-12
    end

    # 3) Markov は情報が平均だけなので緩い。Cantelli/Paley-Zygmund/分散情報で改善余地。
    #    ここでは「平均だけ」 bound が a < mu だと非情報 (>1) になることも確認。
    @test markov_bound(1.0, 0.5) == 2.0 # 無情報（>1）
    @test markov_bound(1.0, 1.0) == 1.0
    @test markov_bound(1.0, 5.0) == 0.2

    @printf("Markov: firefly mu=%.2f P(Z>=100)=%.4f == bound %.4f (tight); P(Z>=50)=%.4f <= %.4f; a<mu => bound>1 (non-informative)\n",
            mu, prob_ge(z, p, 100.0), markov_bound(mu, 100.0), prob_ge(z, p, 50.0), markov_bound(mu, 50.0))
end
