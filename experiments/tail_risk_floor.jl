# julia --startup-file=no experiments/tail_risk_floor.jl
# レア/ゼロヒット・レベルの尾部リスク基準の最低サンプル数。
# 二値モデル: 寄与 X in {0, w}, P(X=w)=p, M 本の平均が全て 0 になる確率 (1-p)^M。
# 分散 V = w^2 p(1-p) が小さい深いレベルでも、M が小さいと事後的な見落とし
# (尾部/CVaR 的リスク) は消えない。miss 確率を alpha 以下にする floor を exact 検算。
using Test, Printf

miss_prob(p, M) = (1 - p)^M

# (1-p)^M <= alpha  <=>  M >= log(alpha) / log(1-p)  (両 log は負、除算で不等号が反転)。
tail_floor(p, alpha) = ceil(Int, log(alpha) / log(1 - p))

@testset "Tail-risk sample floor for rare binary levels" begin
    # 厳密有理数: p=1/2, alpha=1/16 では M=4 でちょうど miss=1/16。
    p = 1//2
    @test miss_prob(p, 4) == 1//16
    @test miss_prob(p, 4) <= 1//16
    @test miss_prob(p, 3) == 1//8
    @test miss_prob(p, 3) > 1//16
    @test tail_floor(Float64(p), 1/16) == 4

    # floor は alpha を小さくするほど、p を小さくするほど増える。
    for (p1, p2) in ((0.003, 0.000457), (0.000457, 0.000054))
        @test tail_floor(p2, 0.05) > tail_floor(p1, 0.05)
    end
    @test tail_floor(0.000054, 0.01) > tail_floor(0.000054, 0.05)

    # ノートの深いレベル参照値 (node 計算): n=2000 で L40 の miss ~0.90、
    # alpha=0.05 の floor は p=5.4e-5 で約 5.5 万。
    p40 = 0.000054
    @test isapprox(miss_prob(p40, 2000), 0.8976; atol=2e-3)
    @test tail_floor(p40, 0.05) == 55476
    @test tail_floor(p40, 0.01) == 85279
    # 分散ゼロヒットで M=1 配分は miss 確率 ~1-p (ほぼ 1)。
    @test miss_prob(p40, 1) ≈ 1 - p40

    @printf("L40 p=%.2e: P(0 hits | n=2000)=%.3f, floor(alpha=.05)=%d, floor(.01)=%d\n",
            p40, miss_prob(p40, 2000), tail_floor(p40, 0.05), tail_floor(p40, 0.01))
end
