# julia --startup-file=no experiments/job_market_signaling.jl
# Spence の労働市場シグナリング (分離均衡) exact core。
# 隠された型 (生産性 θ_H>θ_L) + 型依存のシグナル費用。教育 y の費用が高能力型ほど安い
# (c_H<c_L, 単一交差条件) とき、高能力型だけが教育 y* を選ぶ分離均衡が成立しうる。
# 競争的企業は y>=y* に θ_H、それ未満に θ_L を支払う (期待生産性=賃金)。
#   高能力 IC: θ_H - c_H y* >= θ_L (シグナルしない)  => y* <= (θ_H-θ_L)/c_H
#   低能力 IC: θ_L >= θ_H - c_L y* (模倣しない)      => y* >= (θ_H-θ_L)/c_L
# 分離可能な区間 [(θ_H-θ_L)/c_L, (θ_H-θ_L)/c_H]。Riley の最小費用分離 y*=(θ_H-θ_L)/c_L。
# adverse_selection_lemons (シグナルなしの逆選択・市場崩壊) と moral_hazard_principal_agent
# (契約後の隠れた行動・IC) と並ぶ情報経済の第3の柱。Vickrey オークションの情報レントとも接続。
using Test, Printf

high_signal_payoff(θH, cH, y) = θH - cH*y
high_nosignal_payoff(θL) = θL
low_mimic_payoff(θH, cL, y) = θH - cL*y
low_nosignal_payoff(θL) = θL
y_min_separating(θH, θL, cL) = (θH - θL)/cL   # 低能力が模倣しない下限
y_max_separating(θH, θL, cH) = (θH - θL)/cH   # 高能力がシグナルする上限
separating_wage(y, ystar, θH, θL) = y >= ystar ? θH : θL

@testset "Job market signaling: Spence separating equilibrium" begin
    θH, θL = 10//1, 4//1      # 生産性/賃金
    cH, cL = 1//1, 2//1       # 教育の限界費用 (高能力の方が安い: 単一交差)
    gap = θH - θL             # 6

    # 分離区間: 下限 6/c_L=3、上限 6/c_H=6。c_H<c_L なので下限<上限。
    ymin = y_min_separating(θH, θL, cL)
    ymax = y_max_separating(θH, θL, cH)
    @test gap == 6
    @test ymin == 3
    @test ymax == 6
    @test ymin < ymax

    # Riley 最小費用分離 y*=ymin=3。
    ystar = ymin

    # 高能力 IC: y*=3 でシグナル利得 10-3=7 >= 無シグナル賃金 4 (上限 y<=6 を満たす)。
    @test high_signal_payoff(θH, cH, ystar) == 7
    @test high_signal_payoff(θH, cH, ystar) >= high_nosignal_payoff(θL)
    @test ystar <= ymax

    # 低能力 IC: y*=3 の模倣利得 10-2*3=4 <= 無シグナル 4 (下限 y>=3 で結合・模倣阻止)。
    @test low_mimic_payoff(θH, cL, ystar) == 4
    @test low_mimic_payoff(θH, cL, ystar) <= low_nosignal_payoff(θL)
    @test ystar >= ymin

    # 区間内部 y=4 では両 IC が厳密に成立 (高 6>=4, 低模倣 2<=4)。
    @test high_signal_payoff(θH, cH, 4) == 6
    @test high_signal_payoff(θH, cH, 4) >= high_nosignal_payoff(θL)
    @test low_mimic_payoff(θH, cL, 4) == 2
    @test low_mimic_payoff(θH, cL, 4) <= low_nosignal_payoff(θL)

    # 低すぎる y=2: 低能力が模倣 (10-4=6 > 4) し分離不能。
    @test low_mimic_payoff(θH, cL, 2) > low_nosignal_payoff(θL)
    # 高すぎる y=7: 高能力がシグナルを拒否 (10-7=3 < 4)。上限 y=6 で IC が結合。
    @test high_signal_payoff(θH, cH, 7) < high_nosignal_payoff(θL)
    @test high_signal_payoff(θH, cH, ymax) == high_nosignal_payoff(θL)

    # 分離賃金スケジュール: y>=y* で θ_H=10、それ未満で θ_L=4 (競争企業は期待生産性を支払う)。
    @test separating_wage(0, ystar, θH, θL) == θL
    @test separating_wage(2, ystar, θH, θL) == θL
    @test separating_wage(ystar, ystar, θH, θL) == θH
    @test separating_wage(7, ystar, θH, θL) == θH

    # 純粋シグナリングでは教育は生産性を変えず、分離のための散逸的費用 c_H*y*=3。
    # 型が観測可能なら教育不要で高能力は θ_H=10 を得る (ネット 7 = 10-3 がシグナル費用分だけ低い)。
    @test cH*ystar == 3
    @test high_signal_payoff(θH, cH, ystar) == θH - cH*ystar

    @printf("Spence signaling: theta_H=%s theta_L=%s c_H=%s c_L=%s -> separating y* in [%s,%s], Riley least-cost y*=%s; high payoff %s>=%s, low mimic %s<=%s; dissipative cost %s\n",
            string(θH), string(θL), string(cH), string(cL), string(ymin), string(ymax),
            string(ystar), string(high_signal_payoff(θH,cH,ystar)), string(θL),
            string(low_mimic_payoff(θH,cL,ystar)), string(θL), string(cH*ystar))
end
