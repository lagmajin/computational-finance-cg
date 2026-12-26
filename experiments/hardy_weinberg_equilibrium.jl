# julia --startup-file=no experiments/hardy_weinberg_equilibrium.jl
# Hardy-Weinberg 平衡 (集団遺伝学の null モデル) の exact core。
# 対立遺伝子頻度 p (A), q (a), p+q=1。ランダム交配・選択/突然変異/浮動/移動なしのもとで
# 遺伝子型頻度は AA=p², Aa=2pq, aa=q² で、次世代も対立遺伝子頻度・遺伝子型頻度は変わらない。
# 独立・無選択の確率的交配という null は、FSD/convex/ESS の「基準なし・均衡」比較や
# 稀な対立遺伝子 (tail_floor, Gamma-Poisson の稀事象) の保因者頻度 2pq と接続する。
using Test, Printf

aa_freq(p) = p*p                 # AA
het_freq(p, q) = 2*p*q           # Aa
aa_rec_freq(q) = q*q             # aa
allele_from_geno(AA, Aa) = AA + Aa/2   # p' = AA + (1/2)Aa

@testset "Hardy-Weinberg: genotype frequencies and one-generation equilibrium" begin
    # p=q=1/2: AA=1/4, Aa=1/2, aa=1/4。
    p, q = 1//2, 1//2
    @test p + q == 1
    @test aa_freq(p) == 1//4
    @test het_freq(p, q) == 1//2
    @test aa_rec_freq(q) == 1//4
    @test aa_freq(p) + het_freq(p,q) + aa_rec_freq(q) == 1

    # 次世代の対立遺伝子頻度 p'=AA+Aa/2 は p に等しい (均衡)。
    AA, Aa, aa = aa_freq(p), het_freq(p,q), aa_rec_freq(q)
    @test allele_from_geno(AA, Aa) == p

    # 非対称 p=2/5, q=3/5: 4/25, 12/25, 9/25 で和 1、p'=p。
    p2, q2 = 2//5, 3//5
    AA2, Aa2, aa2 = aa_freq(p2), het_freq(p2,q2), aa_rec_freq(q2)
    @test (AA2, Aa2, aa2) == (4//25, 12//25, 9//25)
    @test AA2 + Aa2 + aa2 == 1
    @test allele_from_geno(AA2, Aa2) == p2

    # 稀な対立遺伝子 q では保因者 Aa≈2q (q が小さいと q² の aa より遥かに多い)。
    qr = 1//100
    @test het_freq(1-qr, qr) > aa_rec_freq(qr)
    @test het_freq(1-qr, qr) == 2*(99//100)*(1//100)

    # (p+q)^2 = p²+2pq+q²=1 の恒等式。
    for (pp, qq) in ((1//2,1//2), (2//5,3//5), (99//100,1//100))
        @test pp + qq == 1
        @test aa_freq(pp) + het_freq(pp,qq) + aa_rec_freq(qq) == 1
    end

    @printf("Hardy-Weinberg: p=%s q=%s -> AA=%s Aa=%s aa=%s; p'=AA+Aa/2=%s=p (equilibrium); carrier 2pq for rare q=1/100 = %s\n",
            string(p2), string(q2), string(AA2), string(Aa2), string(aa2),
            string(allele_from_geno(AA2,Aa2)), string(het_freq(99//100,1//100)))
end
