# julia --startup-file=no experiments/pigouvian_tax_externality.jl
# Pigou 税・外部性の exact core。
# 線形需要 MB=a-bQ, 私的限界費用 PMC=c, 限界外部損害 MD=d (生産が社会に与える追加費用)。
# 社会的限界費用 SMC=c+d。規制なし競争は MB=PMC で Q_mkt、社会最適は MB=SMC で Q*。
# 最適 Pigou 税 t*=MD=d を生産者に課すと実効 MC=c+t が SMC に一致し Q* が達成される。
# 過生産 Q_mkt-Q*=d/b の三角損失 DWL=1/2*(d/b)*d=d^2/(2b)。
# tax_incidence_pass_through (弾力性への帰着・法定担税) や monopoly_dwl (市場力) とは別の、
# 外部不経済の内部化という規制/厚生の基本結果。Coase 取引・排出量取引とも接続。
using Test, Printf

market_quantity(a, b, c) = (a-c)//b            # MB = PMC
optimal_quantity(a, b, c, d) = (a-c-d)//b     # MB = SMC = c+d
dwl_externality(a, b, c, d) = d^2//(2*b)      # 過生産の社会的純損失

@testset "Pigouvian tax: internalize externality, optimal quantity and DWL" begin
    a, b, c, d = 10, 1, 2, 1

    Qm = market_quantity(a, b, c)
    Qs = optimal_quantity(a, b, c, d)
    @test Qm == 8
    @test Qs == 7
    @test Qs < Qm

    # 市場均衡 MB=PMC=c、最適 MB=SMC=c+d。
    @test a - b*Qm == c
    @test a - b*Qs == c + d

    # Pigou 税 t=d で生産者実効 MC=c+t=3、需要側 MB(Qs)=3 -> 市場でも Q* が達成。
    t = d
    @test t == 1
    @test c + t == a - b*Qs
    @test t*Qs == 7                 # 税収 d Q*

    # 規制なしの過生産による DWL。
    @test Qm - Qs == d//b
    @test dwl_externality(a, b, c, d) == 1//2

    # 外部性ゼロなら最適=市場・DWL ゼロ。
    @test optimal_quantity(a, b, c, 0) == Qm
    @test dwl_externality(a, b, c, 0) == 0

    # 外部損害が大きいほど最適数量は小さい。
    @test optimal_quantity(a, b, c, 2) < Qs

    @printf("Pigouvian tax: a=%s b=%s c=%s d=%s -> Q_mkt=%s Q*=%s tax=%s revenue=%s DWL=%s; tax=MD internalizes the externality\n",
            string(a), string(b), string(c), string(d), string(Qm), string(Qs),
            string(t), string(t*Qs), string(dwl_externality(a,b,c,d)))
end
