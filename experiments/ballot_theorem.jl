# julia --startup-file=no experiments/ballot_theorem.jl
# Bertrand の選挙 (ballot) 定理 / 反射原理の exact core。
# 候補 A が a 票、B が b 票 (a>b) を得たとき、開票のどの接頭辞でも A が B より
# 常に厳密に多い確率は (a-b)/(a+b)。ランダムウォークの反射原理・barrier/hitting
# (gamblers_ruin_barrier.jl, memoryless_survival_hazard.jl, inverse_binomial_stopping.jl)
# と同じ組合せ論的構造を持つ古典的閉形式。
using Test, Printf

ballot_prob(a, b) = (a - b) // (a + b)

# 票の列 seq で A が全接頭辞で B を厳密にリードするか。
function always_ahead(seq)
    ca = cb = 0
    for v in seq
        if v == :A; ca += 1 else cb += 1 end
        ca > cb || return false
    end
    return true
end

@testset "Ballot theorem: strict-lead count = (a-b)/(a+b)" begin
    # a=2,b=1 の全 C(3,1)=3 開票順。AAB のみ常時 A リード (ABA は同点, BAA は B 先行)。
    seqs = [(:A,:A,:B), (:A,:B,:A), (:B,:A,:A)]
    leads = [always_ahead(s) for s in seqs]
    @test leads == [true, false, false]
    @test count(leads) == 1
    @test count(leads) // length(seqs) == 1//3   # Int/Int の / は Float になるため // で Rational 比較
    @test ballot_prob(2, 1) == 1//3

    # 閉形式の exact Rational 検算。
    @test ballot_prob(3, 1) == 1//2     # (3-1)/4
    @test ballot_prob(4, 2) == 1//3     # 2/6
    @test ballot_prob(3, 0) == 1        # 全票 A なら常にリード
    @test ballot_prob(5, 3) == 1//4     # 2/8

    # 差 a-b が大きいほどリード確率は高い (固定 b で a 増)。
    @test ballot_prob(4, 1) > ballot_prob(2, 1)
    # 同点に近いほど低い。
    @test ballot_prob(3, 2) < ballot_prob(3, 1)

    # 反射原理的解釈: ランダムウォーク (+1=A票, -1=B票) が 0 を一度も割らずに
    # 正であり続ける確率。barrier/hitting 問題の組合せ論版。
    @printf("Ballot: a=2,b=1 strict-lead sequences %s -> P=%s = (a-b)/(a+b); (3,1)->%s, (4,2)->%s\n",
            string(count(leads)), string(ballot_prob(2,1)),
            string(ballot_prob(3,1)), string(ballot_prob(4,2)))
end
