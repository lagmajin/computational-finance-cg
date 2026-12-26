# julia --startup-file=no experiments/jackknife_bias.jl
# Jackknife (leave-one-out) バイアス推定・補正と pseudo-value の exact core。
# 非線形プラグイン推定量の O(1/n) バイアスを、g の導関数なしに LOO 再計算で見積もる。
# SNIS 比バイアス (snis_ratio_bias.jl)・delta 法二次バイアス (delta_method_ratio.jl,
# jensen_convexity_bias.jl) の resampling 版の相棒。subsampling_ci.jl がサブサンプル CI、
# こちらは leave-one-out によるバイアス補正と pseudo-value (Tukey)。
using Test, Printf

loo_means(xs) = [sum(xs[j] for j in eachindex(xs) if j != i) / (length(xs)-1)
                 for i in eachindex(xs)]

g(x) = x^2

@testset "Jackknife leave-one-out bias and pseudo-values" begin
    xs = [0//1, 1//1, 2//1]
    n = length(xs)

    # 全標本平均とプラグイン θhat=g(Xbar)=Xbar^2。
    xbar = sum(xs) / n
    @test xbar == 1
    theta_hat = g(xbar)
    @test theta_hat == 1

    # LOO 平均 [3/2, 1, 1/2] と LOO 推定値 [9/4, 1, 1/4]。
    lm = loo_means(xs)
    @test lm == [3//2, 1//1, 1//2]
    loo_theta = g.(lm)
    @test loo_theta == [9//4, 1//1, 1//4]

    # LOO 平均 θ_(.) = 7/6。
    theta_dot = sum(loo_theta) / n
    @test theta_dot == 7//6

    # Jackknife バイアス推定 (n-1)(θ_(.)-θhat) = 1/3 (正: 上向きプラグイン・バイアス)。
    bias_jk = (n-1)*(theta_dot - theta_hat)
    @test bias_jk == 1//3
    @test bias_jk > 0

    # 補正 θ_J = n θhat -(n-1) θ_(.) = θhat - bias = 2/3。
    theta_J = n*theta_hat - (n-1)*theta_dot
    @test theta_J == 2//3
    @test theta_J == theta_hat - bias_jk
    @test theta_J < theta_hat    # 上向きバイアスを除去する方向

    # Pseudo-values ψ_i = n θhat -(n-1) θ_(i); その平均は θ_J に一致。
    pseudos = [n*theta_hat - (n-1)*loo_theta[i] for i in 1:n]
    @test pseudos == [-3//2, 1//1, 5//2]
    @test sum(pseudos)/n == theta_J

    # 接続: E[Xbar^2]=mu^2+sigma^2/n > mu^2 (Jensen/delta) と同じ上向き O(1/n)。
    # jackknife は g の導出なしに LOO でそのバイアスを非パラメトリックに見積もる。
    # ここでは固定標本の機構・符号・補正値を exact 検算。真の μ² への一致性は別問題。

    @printf("Jackknife Xbar^2 on [0,1,2]: theta_hat=%s LOO thetas=%s theta_dot=%s bias_jk=%s corrected theta_J=%s; pseudo mean=%s\n",
            string(theta_hat), string.(loo_theta), string(theta_dot),
            string(bias_jk), string(theta_J), string(sum(pseudos)/n))
end
