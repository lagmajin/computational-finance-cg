# julia --startup-file=no experiments/esscher_tilt_is.jl
# 金融レアイベント IS の Esscher 変換/指数傾斜 (連続提案版のゼロ分散 IS)。
# 標準正規 p=N(0,1), 指数ペイオフ f(x)=exp(theta x)。
# 指数傾斜 q*=N(theta,1) は f*p に比例する密度で、IS 重みが x によらず一定。
using Test, Printf

# log p(x)/q*(x): p=phi(x), q*=phi(x-theta)。
log_lr(x, theta) = -theta*x + theta^2/2
# IS 推定量 f(x) p/q* = exp(theta x) * exp(log_lr)。
is_weight(x, theta) = exp(theta*x + log_lr(x, theta))
# 目標 E_p[exp(theta X)] = exp(theta^2/2)。
target_mean(theta) = exp(theta^2/2)

@testset "Esscher tilt zero-variance importance sampling" begin
    for theta in (0.5, 1.0, 2.0)
        c = target_mean(theta)
        # どの x でも IS 重みは目標平均と同じ定数 (ゼロ分散)。
        for x in (-2.0, -0.5, 0.0, 0.5, 2.0, 3.1)
            @test isapprox(is_weight(x, theta), c; rtol=1e-12)
        end
        # 傾斜平均は nu = mu0 + theta sigma^2 (標準正規では theta)。
        @test isapprox(0 + theta*1, theta; atol=1e-12)
        @printf("theta=%.1f q*=N(%.1f,1): constant IS weight=%.5f\n", theta, theta, c)
    end
    # theta=0 では傾斜なし・重み 1・目標 1。
    @test is_weight(0.0, 0.0) == 1.0
    @test target_mean(0.0) == 1.0
end
