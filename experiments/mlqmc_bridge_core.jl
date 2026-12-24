# julia --startup-file=no experiments/mlqmc_bridge_core.jl
# MLQMC × Brownian/Haar 橋順序の exact core: ブラウン橋の中点条件付き分散と
# dyadic な Haar 分散階層。粗いスケールの座標ほど分散が大きく、QMC の最初の
# 数次元に分散を集める (実効次元削減) 理由を与える。
using Test, Printf

# 区間 [a,c] のブラウン運動の中点 b における橋 innovation の条件付き分散。
bridge_var(a, b, c) = (b-a)*(c-b)/(c-a)

@testset "Brownian bridge / Haar variance hierarchy" begin
    # [0,1] の中点 1/2: (1/2)(1/2)/1 = 1/4。
    @test bridge_var(0//1, 1//2, 1//1) == 1//4
    # 四分点: 区間 [0,1/2], [1/2,1] の中点 1/4, 3/4 でそれぞれ 1/8。
    @test bridge_var(0//1, 1//4, 1//2) == 1//8
    @test bridge_var(1//2, 3//4, 1//1) == 1//8
    # 八分点: 区間 [0,1/4] の中点 1/8 で 1/16。
    @test bridge_var(0//1, 1//8, 1//4) == 1//16

    # dyadic 階層: 区間長 h の中点分散は h/4。深さ j で h=2^{-j}, 個数 2^j。
    for (j, (h, cnt)) in enumerate(((1//1,1), (1//2,2), (1//4,4), (1//8,8)))
        v = h/4
        @test v == bridge_var(0//1, h/2, h)
        @test cnt == 2^(j-1)
    end

    # 粗い座標ほど分散が大きい (QMC の先頭次元に置く動機)。
    @test 1//4 > 1//8 > 1//16 > 1//32

    # 16 ステップ: 終端 W_1 (var 1) + 15 橋 innovation の独立座標。
    # 分散の和 (終端 1 + 1/4 + 2*(1/8) + 4*(1/16) + 8*(1/32)) = 2。
    total = 1 + 1//4 + 2*(1//8) + 4*(1//16) + 8*(1//32)
    @test total == 2

    @printf("bridge midpoint variances 1/4 > 1/8 > 1/16 > 1/32; 16-coord sum=%s\n",
            string(total))
end
