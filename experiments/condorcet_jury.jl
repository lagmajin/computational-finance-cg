# julia --startup-file=no experiments/condorcet_jury.jl
# Condorcet 陪審定理 (多数決の情報集約) の exact core。
# n 人が独立に確率 p>1/2 で正しいとき、多数決 (n=3 では >=2 正解) の正解確率は
#   P3 = C(3,2) p²(1-p) + p³ = 3p² - 2p³。
# p>1/2 で集団は個人より賢く、n 増で 1 に近づく。p<1/2 では逆に多数決は悪化する。
# Vickrey オークション (auction_revenue_equivalence.jl)・Nash/PD (nash_prisoners_dilemma.jl,
# mixed_strategy_nash.jl) と並ぶ社会選択/メカニズムの古典で、ブートストラップ/FDR 選抜・
# アンサンブル MC の「独立な多数決による分散低減」とも確率的に共通する。
using Test, Printf

# 3 人多数決 (>=2 正解) の正解確率。
majority3(p) = 3*p^2*(1-p) + p^3     # = 3p² - 2p³

@testset "Condorcet jury: majority amplifies competence only when p>1/2" begin
    # p=3/5 (>1/2): 3*(9/25)*(2/5)+27/125 = 54/125+27/125 = 81/125。
    p = 3//5
    @test majority3(p) == 81//125
    @test majority3(p) > p                 # 集団 0.648 > 個人 0.6

    # 境界 p=1/2 では多数決も 1/2 (情報的優位なし)。
    @test majority3(1//2) == 1//2

    # p=4/5: 3*16/25 - 2*64/125 = 240/125-128/125 = 112/125 > 4/5。
    @test majority3(4//5) == 112//125
    @test majority3(4//5) > 4//5

    # p<1/2 では逆効果: p=1/5 で 13/125=0.104 < 0.2。
    pl = 1//5
    @test majority3(pl) == 13//125
    @test majority3(pl) < pl

    # 単調: p が上がると多数決正解率も上がる (0<p<1)。
    @test majority3(4//5) > majority3(3//5) > majority3(1//2)

    # 独立・同じ p という仮定が重要 (相関・異質能力では増幅は弱まる)。
    # design effect / CRN の正相関が平均の情報量を割り引くのと同じ注意。

    @printf("Condorcet jury: p=3/5 majority3=%s (>p=%s); p=4/5 -> %s; p=1/5 -> %s (<p, wisdom requires competence+independence)\n",
            string(majority3(3//5)), string(3//5), string(majority3(4//5)), string(majority3(1//5)))
end
