# julia --startup-file=no experiments\monty_hall.jl
# Monty Hall 問題の exact 条件付き確率 core。
# 3 扉に1台の車、2匹の山羊。競技者は扉1を選び、司会者は車でも競技者選択でもない
# 山羊扉を開ける。残った未開扉へ切り替えると車確率 2/3、固執は 1/3。
# 司会者が「開けられる扉」を情報として濾過する (選択的に開く) 点で、情報非対称・
# winner's curse・FDR/選択 (selection_bias_fdr.jl, adverse_selection_lemons.jl) と
# 同じ「条件付き情報と選択」の古典確率例。
using Test, Printf

@testset "Monty Hall: switch wins 2/3, stay wins 1/3" begin
    pick = 1
    # (車位置, 司会者が開ける扉, 切替先, 切替で勝つか)。司会者は車扉と pick を避ける。
    outcomes = [
        (1, 2, 3, false),  # 車=1: 司会は2(または3)を開く; 切替先3は山羊 -> 負け (固執なら勝ち)
        (2, 3, 2, true),   # 車=2: 開けられる山羊扉は3; 切替先2=車 -> 勝ち
        (3, 2, 3, true),   # 車=3: 開けられる山羊扉は2; 切替先3=車 -> 勝ち
    ]
    p = 1//3

    # 司会者が開けた扉は車でも競技者の最初の選択でもない (情報の妥当性)。
    for (car, opened, switch_to, _) in outcomes
        @test opened != car
        @test opened != pick
        @test switch_to != opened && switch_to != pick
    end

    stay_wins   = sum(p for (car, opened, sw, w) in outcomes if car == pick)
    switch_wins = sum(p for (car, opened, sw, w) in outcomes if w)
    @test stay_wins == 1//3
    @test switch_wins == 2//3

    # 列挙の勝敗フラグとも一致。
    @test count(w for (_,_,_,w) in outcomes) == 2
    @test count(!w for (_,_,_,w) in outcomes) == 1

    # 直感との対比: 司会者がランダムに開けたのではなく「山羊を知っていて避ける」ため、
    # 残る他方の未開扉に確率 2/3 が濃縮される。切替が情報を利用した最適応答。
    @printf("Monty Hall: pick=1, host opens goat; stay wins %s, switch wins %s (switch exploits host's filtered information)\n",
            string(stay_wins), string(switch_wins))
end
