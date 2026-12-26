# julia --startup-file=no experiments/allais_paradox.jl
# Allais のパラドックス (共通結果効果 / certainty effect) の exact core。
# 期待効用 (EUT) の独立性公理では、共通の結果 branch を除去しても選好は変わらないが、
# 確実な 1M への確実性効果が (A≻B) と (D≻C) の逆転を誘発し、EUT と矛盾する。
# prospect_loss_aversion.jl (損失回避/価値関数)・hyperbolic_discounting.jl (時間)・
# FSD (stochastic_dominance_fsd.jl) と並ぶ行動決定論の古典的逆説。
using Test, Printf

@testset "Allais paradox: common-consequence cancellation and EV structure" begin
    # 問題1: A=確実に 1M。B=(0.89:1M, 0.10:5M, 0.01:0)。
    # 問題2: C=(0.11:1M, 0.89:0), D=(0.10:5M, 0.90:0)。単位 M。
    # 期待値 (Rational)。
    EV_A = 1
    EV_B = 89//100*1 + 10//100*5 + 1//100*0
    EV_C = 11//100*1 + 89//100*0
    EV_D = 10//100*5 + 90//100*0
    @test EV_A == 1
    @test EV_B == 139//100      # 1.39
    @test EV_C == 11//100       # 0.11
    @test EV_D == 1//2          # 0.50

    # 共通結果 0.89 の 1M branch を A,B から除去すると C,D に写る (common consequence)。
    # A = 0.89*(1M) + 0.11*(1M);  B = 0.89*(1M) + [0.10*5M + 0.01*0 + 0.89*0]。
    # 除去後: A' = 0.11*1M + 0.89*0 = C,  B' = 0.10*5M + (0.01+0.89)*0 = D。
    @test 89//100 + 11//100 == 1                 # A の確率分解
    @test 89//100 + 10//100 + 1//100 == 1        # B の確率分解
    @test 10//100*5 + (1//100 + 89//100)*0 == 10//100*5   # B の 0.89 を 0 へ統合
    @test 11//100*1 + 89//100*0 == EV_C
    @test 10//100*5 + 90//100*0 == EV_D

    # EUT 独立性: A≻B なら共通 branch 除去後も C≻D のはず (選好は共通項で変わらない)。
    # しかし EV は B>A (1.39>1) かつ D>C (0.50>0.11) で、線形 EV なら B と D が一貫選択。
    # 実験的には確実性効果で A と D が選ばれやすく、A≻B & D≻C は EUT 独立性に矛盾する。
    @test EV_B > EV_A          # 期待値だけなら B
    @test EV_D > EV_C          # 問題2 では D (これは確実性効果と整合)
    # パラドックスの核心は A≻B (確実な 1M への選好) と D≻C の組が EUT では非整合なこと。
    # ここでは選好の「逆転の構造」を exact な EV/共通項除去で固定し、行動パターンは note 参照。

    @printf("Allais: EV A=%s B=%s (B higher EV); C=%s D=%s; common 0.89 branch cancels A->C, B->D, yet certainty effect favors A then D (EUT independence violation)\n",
            string(EV_A), string(EV_B), string(EV_C), string(EV_D))
end
