# julia --startup-file=no experiments/newsvendor_critical_fractile.jl
# Newsvendor (新聞販売) の critical fractile / 最適在庫の exact core。
# 確定 EOQ (eoq_batch_size.jl) と違い、需要が確率的で「多すぎ/少なすぎ」の片側コストがある。
# 過剰コスト Co (overage), 不足コスト Cu (underage)。最適発注 Q* は
#   F(Q*-1) < Cu/(Cu+Co) <= F(Q*)   (最小の Q with CDF >= 臨界比率)。
# 分位点/ES/tail-floor と同じ「片側リスクを臨界確率で表す」OR/リスク古典。
using Test, Printf

# 需要 d, 発注 Q: 余りは Co/個、不足は Cu/個 の期待コスト。
newsvendor_cost(Q, dvals, probs, Co, Cu) =
    sum(probs[i] * (Co*max(Q-dvals[i], 0) + Cu*max(dvals[i]-Q, 0))
        for i in eachindex(dvals))

cdf_at(vals, probs, q) =
    sum((vals[i] <= q) ? probs[i] : 0//1 for i in eachindex(vals))

critical_ratio(Cu, Co) = Cu / (Cu + Co)

# 離散需要で臨界比率を満たす最小 Q。
function optimal_Q(dvals, probs, Cu, Co)
    crit = critical_ratio(Cu, Co)
    for q in minimum(dvals):maximum(dvals)
        if cdf_at(dvals, probs, q) >= crit
            return q
        end
    end
    return maximum(dvals)
end

@testset "Newsvendor: critical fractile and expected cost minimizer" begin
    # 需要 {0,1,2,3}, 確率 1/8,3/8,3/8,1/8。CDF: 1/8, 1/2, 7/8, 1。
    dvals = [0, 1, 2, 3]
    probs = [1//8, 3//8, 3//8, 1//8]
    @test cdf_at(dvals, probs, 0) == 1//8
    @test cdf_at(dvals, probs, 1) == 1//2
    @test cdf_at(dvals, probs, 2) == 7//8
    @test cdf_at(dvals, probs, 3) == 1

    # Co=Cu=1: 臨界 1/2 -> 最小 Q は 1 (F(1)=1/2)。
    Co, Cu = 1, 1
    @test critical_ratio(Cu, Co) == 1//2
    @test optimal_Q(dvals, probs, Cu, Co) == 1
    # 期待コスト exact: C0=3/2, C1=3/4 (Q=2 とは臨界点で同値)。
    @test newsvendor_cost(0, dvals, probs, Co, Cu) == 3//2
    @test newsvendor_cost(1, dvals, probs, Co, Cu) == 3//4
    @test newsvendor_cost(1, dvals, probs, Co, Cu) <=
          newsvendor_cost(3, dvals, probs, Co, Cu)

    # Cu=7, Co=1: 臨界 7/8 -> F(1)=1/2 < 7/8, F(2)=7/8 で Q*=2。
    Cu7 = 7
    @test critical_ratio(Cu7, Co) == 7//8
    @test optimal_Q(dvals, probs, Cu7, Co) == 2
    # 期待コスト exact: C0=21/2, C1=9/2, C2=3/2, C3=3/2。
    C = [newsvendor_cost(Q, dvals, probs, Co, Cu7) for Q in 0:3]
    @test C == [21//2, 9//2, 3//2, 3//2]
    # Q=2 が最小 (臨界比率 F(2)=7/8 で 3 単位目の限界期待利得 0 -> Q=3 と同値)。
    @test C[3] <= C[1] && C[3] <= C[2] && C[3] <= C[4]  # Q=2 (index 3)

    # 不足コスト Cu をさらに上げると臨界比率↑、Q* は 3 (最大)。
    @test optimal_Q(dvals, probs, 100, 1) == 3
    # 過剰コスト Co が大きいと臨界比率↓、Q* は小さいまま。
    @test optimal_Q(dvals, probs, 1, 100) == 0

    @printf("Newsvendor: demand 0..3 p=(1,3,3,1)/8; Co=Cu=1 crit=1/2 Q*=1 cost=%s; Cu=7 crit=7/8 Q*=2 costs C0..3=(21/2,9/2,3/2,3/2); high Cu -> Q*=3\n",
            string(newsvendor_cost(1, dvals, probs, 1, 1)))
end
