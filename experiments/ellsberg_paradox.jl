# julia --startup-file=no experiments/ellsberg_paradox.jl
# Ellsberg パラドックス (曖昧性回避) exact core。
# Urn A は赤/黒 50/50 と既知 (p_A=1/2)。Urn B は赤/黒の比率が不明 (0..100)。
# 典型選好は R_A≻R_B かつ B_A≻B_B (既知確率を好む)。単一の加法的事前確率 p=P(red_B) では
# この2つは両立できない: R_A≻R_B は 1/2>p (p<1/2)、B_A≻B_B は 1/2>1-p (p>1/2) を要求し矛盾。
# maxmin/α-MEU や DRO/entropic risk の多重事前・頑健化がこの曖昧性への応答。
# allais_paradox (既知リスクの確実性効果)・prospect_loss_aversion・entropic_risk_esscher_dro /
# dro_chi_square_ambiguity と接続。Allais が「リスク」、Ellsberg は確率自体が不明な「曖昧性」。
using Test, Printf

red_A_preferred(p) = 1//2 > p          # R_A (既知 1/2) > R_B (主観 p)
black_A_preferred(p) = 1//2 > (1-p)    # B_A (既知 1/2) > B_B (主観 1-p)
ellsberg_contradiction(p) = red_A_preferred(p) && black_A_preferred(p)

@testset "Ellsberg paradox: no single prior rationalizes both known-urn preferences" begin
    # 既知 urn A はどちらの色も 1/2。
    @test 1//2 == 1//2

    grid = [0//1, 1//4, 1//2, 3//4, 1//1]

    # どの単一 p でも「A 赤 > B 赤」と「A 黒 > B 黒」は同時に成立しない。
    for p in grid
        @test ellsberg_contradiction(p) == false
    end

    # p<1/2 なら赤 A 優位だが黒 A 優位ではない; p>1/2 なら逆。p=1/2 は無差別 (厳密優位なし)。
    @test red_A_preferred(1//4) == true
    @test black_A_preferred(1//4) == false
    @test red_A_preferred(3//4) == false
    @test black_A_preferred(3//4) == true
    @test red_A_preferred(1//2) == false
    @test black_A_preferred(1//2) == false

    # 曖昧 urn B の maxmin 的 worst-case は赤・黒どちらも 0 (p=0 または p=1)。
    @test minimum(p for p in grid) == 0
    @test minimum(1-p for p in grid) == 0
    @test 1//2 > 0   # 既知 urn A の 1/2 が maxmin の B 賭け (worst 0) より高い

    @printf("Ellsberg: known urn A=1/2 each; R_A>R_B needs p<1/2, B_A>B_B needs p>1/2 -> no additive prior; maxmin B worst-case 0 vs A 1/2 (ambiguity aversion)\n")
end
