# julia --startup-file=no experiments/monopoly_dwl.jl
# 独占企業の利潤最大化と死荷重損失 (DWL) の exact core (ミクロ・産業組織)。
# 線形需要 P=a-bQ, 一定限界費用 c。総収入 R=aQ-bQ², MR=a-2bQ。
#   独占 Q*=(a-c)/(2b), P*=(a+c)/2;  完全競争 Qc=(a-c)/b, P=c。
#   DWL = (1/2)(Qc-Q*)(P*-c) = (a-c)²/(8b)。
# EOQ/newsvendor の OR 最適化が在庫・コストなら、こちらは市場力と厚生三角。
using Test, Printf

monopoly_Q(a, b, c) = (a-c)//(2b)
monopoly_P(a, b, c) = (a+c)//2
competitive_Q(a, b, c) = (a-c)//b
dwl(a, b, c) = (a-c)^2 // (8b)

@testset "Monopoly: MR=MC, markup, deadweight loss triangle" begin
    # a=10, b=1, c=2。
    a, b, c = 10, 1, 2

    Qs = monopoly_Q(a, b, c)
    Ps = monopoly_P(a, b, c)
    Qc = competitive_Q(a, b, c)
    @test Qs == 4
    @test Ps == 6
    @test Qc == 8

    # MR=a-2bQ*=c で利潤最大化の FOC。
    @test a - 2*b*Qs == c

    # 独占は競争より少なく高い。
    @test Qs < Qc
    @test Ps > c

    # DWL 三角 = 1/2 (Qc-Qs)(Ps-c) = 1/2 *4*4 = 8 = (a-c)^2/(8b)。
    @test Qc - Qs == 4
    @test Ps - c == 4
    @test (Qc-Qs)*(Ps-c)/2 == 8
    @test dwl(a, b, c) == 8

    # 限界費用 c が上がると数量は減り DWL も変化する (a>c の領域)。
    @test monopoly_Q(a, b, 4) < Qs
    # 価格切片 a が大きいほど DWL は増える (同 b,c)。
    @test dwl(12, b, c) > dwl(a, b, c)

    @printf("Monopoly: demand P=%s-%sQ, MC=%s -> Q*=%s P*=%s (MR=MC); competitive Qc=%s; DWL triangle=%s\n",
            string(a), string(b), string(c), string(Qs), string(Ps), string(Qc), string(dwl(a,b,c)))
end
