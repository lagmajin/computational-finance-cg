# julia --startup-file=no experiments/information_ratio_breadth.jl
# Grinold-Kahn アクティブ運用の fundamental law: IR ≈ IC * sqrt(BR) の exact core。
# IR=アクティブリターン/アクティブリスク、IC=予測と実現の相関 (スキル)、BR=年間の独立ベッツ数。
# 金融の能動運用で「スキル IC と独立な賭け数 BR の √ で IR が決まる」古典則で、
# MC の √n 標準誤差・ESS/Kish の有効試行数・相関サンプル design effect
# (correlated_design_effect.jl)・FDR/Deflated Sharpe の試行数 (selection_bias_fdr.jl) と
# 同じ「独立な情報量だけが √ で効く」構造をアクティブ運用へ輸入する。
using Test, Printf

# Fundamental law (独立ベッツ): IR = IC * sqrt(BR)。
information_ratio(IC, BR) = IC * sqrt(BR)

# 相関するベッツの有効 breadth: BR_eff = BR / [1 + (BR-1) rho] (= neff と同じ)。
# 平均・分散の design effect と同じ恒等式をアクティブ賭け数に適用。
effective_breadth(BR, rho) = BR / (1 + (BR - 1)*rho)

@testset "Fundamental law: IR = IC sqrt(breadth), independence caveat" begin
    IC = 1//2

    # BR=1,4,9,16 (平方数) で sqrt が厳密 Rational。
    @test information_ratio(IC, 1) == 1//2
    @test information_ratio(IC, 4) == 1
    @test information_ratio(IC, 9) == 3//2
    @test information_ratio(IC, 16) == 2

    # √ スケーリング: 4 倍の breadth -> 2 倍の IR。
    @test information_ratio(IC, 16) == 2 * information_ratio(IC, 4)
    @test information_ratio(IC, 9) == 3 * information_ratio(IC, 1)

    # IR は IC (スキル) に線形: BR=4 で IC 1/4 -> 1/2, IC 1/2 -> 1。
    @test information_ratio(1//4, 4) == 1//2
    @test information_ratio(1//2, 4) == 1
    @test information_ratio(1//2, 4) == 2 * information_ratio(1//4, 4)

    # スキルゼロなら IR ゼロ (breadth だけでは超過リターンは出ない)。
    @test information_ratio(0, 100) == 0

    # 独立 rho=0: 有効 breadth = BR。
    @test effective_breadth(8, 0) == 8
    # 完全相関 rho=1: 有効 breadth=1 (何個賭けても独立な情報は1個分)。
    @test effective_breadth(8, 1) == 1
    # 正相関 rho=1/4, BR=8: DEFF=1+7/4=11/4, BR_eff=32/11 (correlated_design_effect と同値)。
    @test effective_breadth(8, 1//4) == 32//11
    @test effective_breadth(8, 1//4) < 8
    # IR_eff = IC sqrt(BR_eff) < IC sqrt(BR): 相関は √breadth の恩恵を減らす。
    BR_eff = effective_breadth(8, 1//4)
    @test BR_eff < 8
    @test information_ratio(Float64(IC), Float64(BR_eff)) < information_ratio(Float64(IC), 8.0)

    # 注意: FDR/Deflated Sharpe の winner's curse (selection_bias_fdr.jl) と同様、
    # 名目的な BR/試行回数を増やしても、それらが相関・多重選択された候補なら
    # 独立な breadth は小さく、見かけの IR/Sharpe は膨らむ。ここでは独立 BR の理想則。

    @printf("Fundamental law: IC=%s BR=1,4,9,16 -> IR=%s,%s,%s,%s; corr rho=1/4 BR=8 -> BR_eff=%s (<8), IR_eff reduced\n",
            string(IC),
            string(information_ratio(IC,1)), string(information_ratio(IC,4)),
            string(information_ratio(IC,9)), string(information_ratio(IC,16)),
            string(BR_eff))
end
