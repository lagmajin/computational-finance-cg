# julia --startup-file=no experiments/pinsker_kl_tv.jl
# Pinsker / Bretagnolle-Huber 不等式: KL から全変動距離 TV への普遍変換の exact core。
# 金融の確率モデル誤差・IS 提案分布とターゲットの乖離、DRO 曖昧さ球 (chi-square/KL) と
# 同じ情報幾何の基準。Le Cam (Bin-Poisson TV<=n p^2)、Chernoff/KL レート、Kelly/Gibbs
# (kl_div) の KL スレッドを「KL -> TV の汎用 bound」で束ねる。TV 自体は離散で厳密 Rational。
using Test, Printf

# TV(P,Q) = (1/2) sum |p_i-q_i| = sum_{p_i>q_i}(p_i-q_i) = max_A |P(A)-Q(A)|。
tv_half_l1(p, q) = (1//2) * sum(abs(p[i] - q[i]) for i in eachindex(p))
tv_positive(p, q) = sum((p[i] > q[i]) ? (p[i] - q[i]) : 0//1 for i in eachindex(p))

function kl_div(p, q)
    s = 0.0
    for i in eachindex(p)
        p[i] == 0 && continue
        q[i] == 0 && return Inf
        s += Float64(p[i]) * log(Float64(p[i]) / Float64(q[i]))
    end
    return s
end

pinsker_bound(kl) = sqrt(kl / 2)                 # TV <= sqrt(KL/2)
bh_bound(kl) = sqrt(1 - exp(-kl))               # Bretagnolle-Huber: TV <= sqrt(1-e^{-KL})

@testset "Pinsker / Bretagnolle-Huber KL-to-TV inequalities" begin
    # 1) TV は厳密 Rational で計算でき、3つの定義が一致。
    @test tv_half_l1([1//2, 1//2], [1//2, 1//2]) == 0
    @test tv_half_l1([1, 0], [0, 1]) == 1
    p = [3//4, 1//4]; q = [1//2, 1//2]
    @test tv_half_l1(p, q) == 1//4
    @test tv_positive(p, q) == 1//4
    # 3 分布: P=(1/2,1/2,0), Q=(1/3,1/3,1/3) -> TV=1/3。
    p3 = [1//2, 1//2, 0//1]; q3 = [1//3, 1//3, 1//3]
    @test tv_half_l1(p3, q3) == 1//3
    @test tv_positive(p3, q3) == 1//3
    # TV = max event difference: A={1} で P(A)-Q(A)=1/4 (2点例)。
    @test abs(p[1] - q[1]) == tv_half_l1(p, q)

    # 2) Pinsker / BH が代表例で TV を上から抑える。
    kl = kl_div(p, q)
    tv = Float64(tv_half_l1(p, q))
    @test isapprox(kl, 0.1308; atol=5e-4)
    @test tv == 0.25
    @test tv <= pinsker_bound(kl) + 1e-12
    @test tv <= bh_bound(kl) + 1e-12
    # この KL では Pinsker (0.256) が BH (0.350) よりタイト。
    @test pinsker_bound(kl) < bh_bound(kl)

    # 3) 複数ペアで普遍的に成立 (Rational TV, Float KL)。
    pairs = [
        ([1//2,1//2], [1//2,1//2]),
        ([3//4,1//4], [1//2,1//2]),
        ([9//10,1//10], [1//2,1//2]),
        ([1//2,1//2,0//1], [1//3,1//3,1//3]),
        ([7//10,3//10], [2//5,3//5]),
    ]
    for (pp, qq) in pairs
        t = Float64(tv_half_l1(pp, qq))
        k = kl_div(pp, qq)
        @test t <= pinsker_bound(k) + 1e-9
        @test t <= bh_bound(k) + 1e-9
        @test isapprox(tv_positive(pp, qq), tv_half_l1(pp, qq); atol=1e-12)
    end

    # 4) Bernoulli 特殊形: TV=|p-q|, KL=kl_bernoulli。近い p,q で Pinsker がタイト。
    klb = kl_div([1//2,1//2], [2//5,3//5])  # Ber(0.5) vs Ber(0.4)
    tvb = 0.1
    @test isapprox(klb, 0.0204; atol=5e-4)
    @test tvb <= pinsker_bound(klb) + 1e-12
    @test pinsker_bound(klb) < 0.11   # ~0.101, TV=0.1 に近い

    # 5) サポート欠落: KL=Inf, TV=1。BH は sqrt(1-e^{-Inf})=1 で TV=1 を許す (飽和)。
    kl_inf = kl_div([1, 0], [0, 1])
    @test isinf(kl_inf)
    @test tv_half_l1([1,0], [0,1]) == 1
    @test bh_bound(kl_inf) == 1.0
    # Pinsker は Inf で自明 (sqrt(Inf/2)=Inf)。BH は KL 大でも [0,1] に有界。
    @test pinsker_bound(kl_inf) == Inf

    @printf("Pinsker/KL-TV: P=(3/4,1/4) vs Q=(1/2,1/2): TV=%.3f KL=%.4f Pinsker=%.4f BH=%.4f; Ber(.5||.4) TV=.1 KL=%.4f Pinsker=%.4f; disjoint TV=1 KL=Inf BH=1\n",
            tv, kl, pinsker_bound(kl), bh_bound(kl), klb, pinsker_bound(klb))
end
