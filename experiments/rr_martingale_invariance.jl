# julia --startup-file=no experiments/rr_martingale_invariance.jl
# ロシアンルーレット (RR) と重み補償のマルチンゲール/任意停止による不偏性。
# 1 回の RR: 確率 1-q で打ち切り (寄与 0)、確率 q で生存し重みを w/q に補正。
# 事後の条件付き期待重み = (1-q)*0 + q*(w/q) = w で、RR 抽選は重みのマルチンゲール。
using Test, Printf

# 1 ステップの条件付き期待重み。
rr_conditional_mean(w, q) = (1-q)*0 + q*(w/q)

@testset "RR weight martingale and optional stopping invariance" begin
    w0 = 1//1

    # 1 ステップ: どの q でも条件付き期待重みは w0。
    for q in (1//2, 9//10, 1//4, 1//1)
        @test rr_conditional_mean(w0, q) == w0
    end

    # 一定 q, d 回の RR: 全生存確率 q^d, 補償重み w0/q^d, その積は常に w0。
    q = 1//2
    for d in 1:4
        survival = q^d
        compensated = w0 / q^d
        @test survival * compensated == w0
    end
    @test q^3 == 1//8
    @test w0/q^3 == 8

    # 可変の生存確率 q_i (エネルギー RR がバウンスごとに異なる場合):
    # 全生存確率 Q = prod q_i, 補償倍率 1/Q, 積 Q*(1/Q) = w0。
    qs = (9//10, 4//5, 1//2)
    Q = prod(qs)
    @test Q == 9//25            # 0.9*0.8*0.5 = 0.36
    @test Q * (w0/Q) == w0
    # 各 q_i の 1/q_i 補償の積が 1/Q に等しい。
    @test prod(1//qi for qi in qs) == 1/Q

    # 打ち切られた経路の寄与は 0 で、生存経路の期待寄与は補償前と同じ。
    # 任意の適合停止方針 (q を状態に依存させても) 条件付き平均は各段で保存される。
    @printf("RR martingale: q^d * (w0/q^d)=w0 for constant q; prod q_i * prod(1/q_i)=w0\n")
end
