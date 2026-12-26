# julia --startup-file=no experiments/birthday_collision.jl
# Birthday problem (誕生日/衝突問題) の exact 確率 core。
# N 種類から iid に k 個引くとき、重複なし確率 = product_{i=0}^{k-1}(N-i)/N (k<=N)、
# 少なくとも1組衝突する確率 = 1 - それ。k>N なら鳩の巣原理で衝突確率 1。
# CG のパス/履歴ペア衝突 (camera_pair_roulette.jl, difference_overlap.jl,
# history_overlap.jl)、coupon collector (全被覆は初回衝突より遥か後)、
# 非復元 FPC (hypergeometric_fpc.jl)、reservoir/streaming 標本の基礎となる組合せ論。
using Test, Printf

function no_collision_prob(N, k)
    k > N && return 0//1            # 鳩の巣: N+1 個で必ず衝突
    prod = 1//1
    for i in 0:(k-1)
        prod *= (N - i) // N
    end
    return prod
end
collision_prob(N, k) = 1 - no_collision_prob(N, k)

@testset "Birthday: pair collision probability exact" begin
    # N=3, k=2: 重複なし (3/3)(2/3)=2/3, 衝突 1/3。
    @test no_collision_prob(3, 2) == 2//3
    @test collision_prob(3, 2) == 1//3

    # N=3, k=3: 重複なし (3/3)(2/3)(1/3)=2/9, 衝突 7/9。
    @test no_collision_prob(3, 3) == 2//9
    @test collision_prob(3, 3) == 7//9

    # N=2, k=2: 1*(1/2)=1/2, 衝突 1/2。
    @test collision_prob(2, 2) == 1//2

    # k=1 では衝突なし。
    @test collision_prob(365, 1) == 0

    # k>N (鳩の巣): N=3,k=4 で衝突確率 1。
    @test no_collision_prob(3, 4) == 0
    @test collision_prob(3, 4) == 1

    # k=N でも全種類が1回ずつなら重複なしの可能性は正 (N!/N^N > 0)。
    @test no_collision_prob(3, 3) > 0
    @test no_collision_prob(2, 2) > 0

    # 衝突確率は k 増で単調増、N 増で単調減。
    @test collision_prob(3, 3) > collision_prob(3, 2)
    @test collision_prob(10, 2) < collision_prob(3, 2)

    # 小さい N でも k が √N 程度で衝突が有意になる (誕生日の逆説)。N=365 は Float 参照のみ。
    # ここでは exact Rational の小 N で構造を固定。

    @printf("Birthday: N=3 k=2 collision=%s (no-coll %s); k=3 collision=%s; N=2 k=2=%s; k>N pigeonhole=1; pair-collision root of overlap/coupon/FPC\n",
            string(collision_prob(3,2)), string(no_collision_prob(3,2)),
            string(collision_prob(3,3)), string(collision_prob(2,2)))
end
