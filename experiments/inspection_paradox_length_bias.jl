# julia --startup-file=no experiments/inspection_paradox_length_bias.jl
# Inspection paradox / length-biased renewal の exact core。
# ランダムな時刻に更新区間を検査すると、長い区間ほど検査時点を含む確率が高い。
# 通常の区間分布 X (mean μ=E[X], E[X²]) に対し、検査時点が入る区間の長さの分布は
#   q(x) = x p(x) / μ  (length-biased),   その平均 = E[X²]/E[X] >= E[X]。
# ランダム wall-clock でパス/トラバーサル/パイロット処理を計測すると長い操作が過重される
# (gpu_pipeline.jl, history_time_budget.jl, pilot_cost.jl のタイミング計測) ことの更新理論版。
# memoryless_survival_hazard.jl の指数/幾何は「残り寿命が平均と同じ」特殊ケースだが、
# 区間全体の長さバイアスは非指数でも一般に生じる。Wald/optional stopping とも接続。
using Test, Printf

mean_x(vals, probs) = sum(probs[i]*vals[i] for i in eachindex(vals))
mean_x2(vals, probs) = sum(probs[i]*vals[i]^2 for i in eachindex(vals))
length_biased_prob(x, p, mu) = x*p/mu
length_biased_mean(m2, mu) = m2/mu

@testset "Inspection paradox: random-time inspection over-samples long intervals" begin
    # 2 点区間 X∈{1,3}, 各 1/2。通常 μ=2, E[X²]=5。
    vals = [1, 3]
    probs = [1//2, 1//2]
    mu = mean_x(vals, probs)
    m2 = mean_x2(vals, probs)
    @test mu == 2
    @test m2 == 5

    # length-biased 確率 q(x)=x p(x)/μ: 短い区間 1 は 1/4、長い区間 3 は 3/4。
    q1 = length_biased_prob(1, 1//2, mu)
    q3 = length_biased_prob(3, 1//2, mu)
    @test q1 == 1//4
    @test q3 == 3//4
    @test q1 + q3 == 1
    @test q3 > 1//2 > q1          # 長い区間が通常確率 1/2 より過重される

    # 検査時点が入る区間の平均長 = E[X²]/E[X] = 5/2 > 通常平均 2。
    lb_direct = q1*1 + q3*3
    @test lb_direct == 5//2
    @test length_biased_mean(m2, mu) == 5//2
    @test length_biased_mean(m2, mu) > mu

    # 決定的 X=c では分散ゼロでバイアスなし (E[X²]/E[X]=c=E[X])。
    c = 5
    @test length_biased_mean(c^2, c) == c

    # 残り寿命の平均も length-biased 区間に依存するが、指数/幾何 (memoryless) では
    # 残り寿命平均が通常平均と一致する特殊化がある (memoryless_survival_hazard.jl)。
    # ここでは区間長バイアス E[X²]/E[X]>=E[X] が一般の更新で成立することを固定。
    for (vv, pp) in (([1,3],[1//2,1//2]), ([1,2,4],[1//3,1//3,1//3]))
        mm = mean_x(vv, pp); m22 = mean_x2(vv, pp)
        @test length_biased_mean(m22, mm) >= mm
    end

    @printf("Inspection paradox: X in {1,3} p=1/2; ordinary mean=%s, length-biased q=(%s,%s), inspected interval mean=%s=E[X^2]/E[X] (>%s); random timing over-weights long ops\n",
            string(mu), string(q1), string(q3), string(lb_direct), string(mu))
end
