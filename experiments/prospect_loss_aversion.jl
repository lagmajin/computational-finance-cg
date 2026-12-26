# julia --startup-file=no experiments/prospect_loss_aversion.jl
# Prospect theory / loss aversion (Kahneman-Tversky) の exact core。
# 期待効用 (CARA: cara_certainty_equivalent.jl) とは別の記述的モデルで、参照点依存・
# 損失回避 λ>1・小確率の過重視を持つ。金融・行動経済学の古典的輸入で、CG/MC の
# 適応パイロット・tail floor・expectile/DRO の「稀な大損失への保守性」に対し、
# 規範的リスク尺度 (ES/expectile/DRO) と記述的バイアス (loss aversion/確率加重) の
# 対応と限界を整理する。piecewise-linear (α=β=1) 部分は厳密 Rational、確率加重は Float 参考。
using Test, Printf

# 価値関数 (参照点からの変化 x): 利得は x、損失は -λ(-x)=λ x (x<0 で λ|x| の負)。
value_pl(x, lambda) = x >= 0 ? x : lambda*x

# 50/50 ギャンブル: 確率 pg で利得 G、それ以外で損失 L (正の大きさ)。
prospect_value(G, L, pg, lambda) =
    pg*value_pl(G, lambda) + (1-pg)*value_pl(-L, lambda)

# 50/50 で受容 (V>=0) する最小利得: G >= λ L。
min_gain_threshold(lambda, L) = lambda*L

# Tversky-Kahneman 確率加重 (Float): 小 p を過重視、γ<1 で逆 S 字。
prob_weight(p, gamma) = p^gamma / (p^gamma + (1-p)^gamma)^(1/gamma)

@testset "Prospect theory: loss aversion, reference dependence, weighting" begin
    λ = 2//1

    # 1) 価値関数: 利得は G、損失は λ 倍の痛み。
    @test value_pl(3, λ) == 3
    @test value_pl(-3, λ) == -6
    @test value_pl(0, λ) == 0

    # 2) 対称・公正な 50/50 (+G/-G, 客観 EV=0) は λ>1 で負の prospect 価値 -> 拒否。
    V_fair = prospect_value(1, 1, 1//2, λ)
    @test V_fair == -1//2
    @test (1-1)/2 == 0                       # 客観 EV = 0
    @test V_fair < 0

    # 3) 受容閾値 G >= λ L。λ=2, L=1: G=1 拒否, G=2 無差別, G=3 受容。
    @test min_gain_threshold(λ, 1) == 2
    @test prospect_value(1, 1, 1//2, λ) < 0     # G=1 < 2L
    @test prospect_value(2, 1, 1//2, λ) == 0    # G=2 = λL: 無差別
    @test prospect_value(3, 1, 1//2, λ) == 1//2 # G=3 > 2L: 受容

    # 4) +EV でも損失回避で拒否される領域: G=3/2, L=1, λ=2。
    #    客観 EV=(G-L)/2=1/4>0 だが prospect V=-1/4<0。
    Gp, Lp = 3//2, 1//1
    EV_obj = (Gp - Lp) / 2
    Vp = prospect_value(Gp, Lp, 1//2, λ)
    @test EV_obj == 1//4
    @test Vp == -1//4
    @test EV_obj > 0 && Vp < 0

    # 5) 参照点依存: 同じ最終資産 W=100 が参照 R で利得/損失に変わる。
    W = 100
    @test value_pl(W - 90, λ) == 10      # R=90: +10 利得
    @test value_pl(W - 110, λ) == -20    # R=110: -10 損失 -> λ*(-10)=-20
    @test value_pl(W - 90, λ) > 0
    @test value_pl(W - 110, λ) < 0

    # 6) λ が大きいほど公正ギャンブルは拒否されやすい (V が単調減少)。
    V(l) = prospect_value(1, 1, 1//2, l)
    @test V(3//2) > V(2//1) > V(3//1)
    @test V(3//2) == -1//4
    @test V(3//1) == -1

    # 7) 確率加重 (Float 参考): γ<1 で小確率 p=0.05 を過重視 w(p)>p、単調・端点。
    γ = 0.69
    @test isapprox(prob_weight(0.0, γ), 0.0; atol=1e-12)
    @test isapprox(prob_weight(1.0, γ), 1.0; atol=1e-12)
    @test prob_weight(0.05, γ) > 0.05
    @test prob_weight(0.01, γ) < prob_weight(0.1, γ) < prob_weight(0.5, γ) <
          prob_weight(0.9, γ) < prob_weight(0.99, γ)

    @printf("Prospect/loss aversion: lambda=2 fair +1/-1 50/50 V=%s (EV=0 reject); accept threshold G>=%sL; +EV G=3/2,L=1 EV=1/4 but V=%s; w(0.05;gamma=.69)=%.3f>0.05 overweight tail\n",
            string(V_fair), string(λ), string(Vp), prob_weight(0.05, γ))
end
