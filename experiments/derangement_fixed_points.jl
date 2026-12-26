# julia --startup-file=no experiments/derangement_fixed_points.jl
# 完全順列 (derangement: 固定点なし置換) の exact core。
# !n = 固定点が1つもない置換数。漸化式 !n=(n-1)(!(n-1)+!(n-2)), !0=1,!1=0。
# ランダム置換で固定点なし確率 !n/n! は n 増で 1/e に収束する。
# Monty Hall (monty_hall.jl)・ballot (ballot_theorem.jl)・birthday 衝突
# (birthday_collision.jl)・coupon collector と並ぶ古典確率/組合せ論だが、
# 復元 iid の birthday と違い「非復元置換でどの位置も一致しない」対応。
using Test, Printf

fact(n) = prod(1:n; init=1)

function derangement(n)
    n <= 0 && return 1
    n == 1 && return 0
    d0, d1 = 1, 0
    for k in 2:n
        d0, d1 = d1, (k-1)*(d1 + d0)
    end
    return d1
end

derangement_prob(n) = derangement(n) // fact(n)

@testset "Derangements: no fixed point count and probability" begin
    # 厳密値 !0=1, !1=0, !2=1, !3=2, !4=9, !5=44。
    @test derangement(0) == 1
    @test derangement(1) == 0
    @test derangement(2) == 1
    @test derangement(3) == 2
    @test derangement(4) == 9
    @test derangement(5) == 44

    # 確率 !n/n!: n=2 1/2, n=3 1/3, n=4 3/8。
    @test derangement_prob(2) == 1//2
    @test derangement_prob(3) == 1//3
    @test derangement_prob(4) == 3//8

    # 漸化式の検算: !4 = 3(!3+!2)=3(2+1)=9。
    @test 3*(derangement(3)+derangement(2)) == derangement(4)

    # n 増で 1/e≈0.3679 に近づく (n=4 で 0.375, n=5 で 44/120=11/30≈0.3667)。
    @test derangement_prob(5) == 11//30
    @test derangement_prob(5) < derangement_prob(4)   # 3/8=0.375 -> 0.3667
    @test isapprox(Float64(derangement_prob(8)), exp(-1); atol=1e-4)  # 1/e 収束 Float 参照

    # birthday (少なくとも1組衝突) と対照的に、derangement は非復元で全位置が不一致。
    @printf("Derangement: !2=%s !3=%s !4=%s !5=%s; P(no fixed) n=4=%s, n=5=%s -> 1/e~0.3679; vs birthday with-replacement collision\n",
            string(derangement(2)), string(derangement(3)), string(derangement(4)),
            string(derangement(5)), string(derangement_prob(4)), string(derangement_prob(5)))
end
