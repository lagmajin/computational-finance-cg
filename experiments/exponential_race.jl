# julia --startup-file=no experiments/exponential_race.jl
# 競合する指数時計 (exponential race / competing exponentials) の exact core。
# 独立 Exp(λ_i) の最初の発火時刻は min_i Exp(λ_i)=Exp(Σλ)。
# どの時計が最初に鳴るか (勝者) の確率は P(i が最小)=λ_i / Σ_j λ_j。
# ポアソン過程の分割・合流 (poisson_thinning_superposition.jl) の「事象がどのストリーム由来か」、
# M/M/1・Erlang (mm1_queue.jl, erlang_b_loss.jl) の CTMC 状態遷移・競合リスク、
# 稀事象パス分割/ロシアンルーレット的サンプリングの基礎にもなる。
# memoryless_survival_hazard.jl が単一ハザード、thinning が件数分割なら、こちらは競合時計の勝者確率。
using Test, Printf

race_prob(rates, i) = rates[i] / sum(rates)

@testset "Exponential race: winner probability proportional to rate" begin
    # 同率 [1,1]: 各 1/2。
    r1 = [1//1, 1//1]
    @test race_prob(r1, 1) == 1//2
    @test race_prob(r1, 2) == 1//2
    @test sum(race_prob(r1, i) for i in eachindex(r1)) == 1

    # [2,1]: 速い方 (type1) が 2/3、遅い方が 1/3。
    r2 = [2//1, 1//1]
    @test race_prob(r2, 1) == 2//3
    @test race_prob(r2, 2) == 1//3

    # 3 ストリーム [1,2,3]: 1/6, 1/3, 1/2。
    r3 = [1//1, 2//1, 3//1]
    @test race_prob(r3, 1) == 1//6
    @test race_prob(r3, 2) == 1//3
    @test race_prob(r3, 3) == 1//2
    @test sum(race_prob(r3, i) for i in eachindex(r3)) == 1

    # レート 0 のストリームは勝者にならない; 支配的レートは 1 に近づく。
    @test race_prob([0//1, 1//1], 1) == 0
    @test race_prob([100//1, 1//1], 1) > 99//100

    # 合流レートは Σλ (superposition)、勝者由来の分割は λ_i/Σλ (thinning) と整合。
    lam = [4//1, 4//1]
    @test sum(lam) == 8
    @test race_prob(lam, 1) == 1//2   # λA=λB=4 -> 分割 1/2

    @printf("Exponential race: [2,1] winner probs %s,%s; [1,2,3] %s,%s,%s; P(i wins)=lambda_i/sum, superposition/thinning kernel\n",
            string(race_prob(r2,1)), string(race_prob(r2,2)),
            string(race_prob(r3,1)), string(race_prob(r3,2)), string(race_prob(r3,3)))
end
