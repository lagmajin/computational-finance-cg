# julia --startup-file=no experiments/defensive_mixture_is.jl
# 防御的混合 IS (defensive mixture IS, Hesterberg/Owen 系): 提案 q を基底測度 p と混合。
# q_d = alpha*q + (1-alpha)*p, alpha in (0,1)。
# (1) p>0 なら q_d>0 でサポート欠落を修復し、不偏 E_{q_d}[p/q_d * f] = E_p[f]。
# (2) 重みは p/q_d <= 1/(1-alpha) で一様有界 (q=0 の点で等号)。
# 代償: 良い q でも p 側へ引き戻すため分散が増えうる。重い裾/ゼロヒット提案の安全弁。
using Test, Printf

qd_mix(p, q, alpha) = alpha*q + (1-alpha)*p
is_weight(p, qd) = p/qd
is_mean(p, f, q, alpha) = sum(qd_mix(p[k], q[k], alpha) * is_weight(p[k], qd_mix(p[k], q[k], alpha)) * f[k] for k in eachindex(p))
is_second_moment(p, f, q, alpha) = sum(qd_mix(p[k], q[k], alpha) * (is_weight(p[k], qd_mix(p[k], q[k], alpha)) * f[k])^2 for k in eachindex(p))
is_var(p, f, q, alpha) = is_second_moment(p, f, q, alpha) - sum(p[k]*f[k] for k in eachindex(p))^2

@testset "Defensive mixture IS: support repair and weight bound" begin
    p = (1//2, 1//4, 1//4)
    f = (1, 2, 3)
    mu = sum(p[k]*f[k] for k in eachindex(p))
    @test mu == 7//4

    # 提案 q_bad は第3成分のサポートを欠く: 素の IS は項を落として偏る。
    q_bad = (1//2, 1//2, 0//1)
    naive_biased = q_bad[1] * (p[1]/q_bad[1]) * f[1] + q_bad[2] * (p[2]/q_bad[2]) * f[2]
    @test naive_biased == 1
    @test naive_biased - mu == -3//4   # -0.75 の系統誤差

    # 防御的混合は alpha<1 で p のサポートを含み、不偏に戻す。
    for alpha in (0//1, 1//10, 1//2, 9//10)
        @test is_mean(p, f, q_bad, alpha) == mu
        for k in eachindex(p)
            qd = qd_mix(p[k], q_bad[k], alpha)
            w = is_weight(p[k], qd)
            @test qd >= (1-alpha)*p[k]
            @test w <= 1//(1-alpha)    # 一様重み上限
        end
    end

    # q_bad=0 の点では上限に到達 (ここが支配的な裾)。
    alpha = 1//10
    @test is_weight(p[3], qd_mix(p[3], q_bad[3], alpha)) == 10//9
    @test is_weight(p[3], qd_mix(p[3], q_bad[3], alpha)) == 1//(1-alpha)

    # 分散: alpha=0 は素の p サンプリング。q_bad への防御的混合は
    # 欠落成分の重みを 1/(1-alpha) まで増やすので分散は増えるが有限・不偏。
    @test is_var(p, f, q_bad, 0//1) == 11//16
    @test is_var(p, f, q_bad, 1//10) == 1639//1936
    @test is_var(p, f, q_bad, 1//2) == 125//48
    @test is_var(p, f, q_bad, 1//10) > is_var(p, f, q_bad, 0//1)
    @test is_var(p, f, q_bad, 1//2) > is_var(p, f, q_bad, 1//10)

    # 良い提案 q_good では防御的混合は分散を少し押し上げる (安全税) が不偏。
    q_good = (1//3, 1//3, 1//3)
    @test is_mean(p, f, q_good, 1//2) == mu
    # alpha=0.5: qd=[5/12, 7/24, 7/24], weights=[6/5, 6/7, 6/7], var=181/560。
    @test is_var(p, f, q_good, 1//2) == 181//560
    @test is_var(p, f, q_good, 1//2) > 0

    @printf("bad-q naive bias=%.2f; defensive alpha=0.1 unbiased mean=%s var=%.6f (bound %.3f)\n",
            Float64(naive_biased - mu), string(mu), Float64(is_var(p, f, q_bad, 1//10)), 10/9)
end
