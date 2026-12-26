# julia --startup-file=no experiments/jensen_convexity_bias.jl
# Jensen 不等式 / 凸性バイアスの exact core。
# 金融の対数リターン・幾何平均・リスク中立評価（凸 payoff）と同じ構造で、
# CG/統計推定で「非線形変換してから平均」すると系統バイアスが出ることを定量化する。
# 例: log 推定量 E[log Xhat] <= log E[Xhat]、exp 平均、比/分散のプラグイン推定。
# SNIS ratio bias / delta-method 的二次補正の入口になる。
using Test, Printf, Statistics

# 離散分布の期待値
E(z, p, f) = sum(p[i] * f(z[i]) for i in eachindex(z))

@testset "Jensen convexity bias: nonlinear transform creates systematic bias" begin
    # 1) log は凹: E[log X] <= log E[X]（AM-GM の母）
    x = [1.0, 4.0, 16.0]
    p = [1 / 3, 1 / 3, 1 / 3]
    mu = E(x, p, identity)
    elog = E(x, p, log)
    @test elog < log(mu)
    @test isapprox(mu, 7.0; atol=1e-12)
    @test isapprox(elog, log(4.0); atol=1e-12) # (log1+log4+log16)/3 = log(4)
    @test isapprox(exp(elog), 4.0; atol=1e-12) # 幾何平均
    # Jensen gap = log(E[X]) - E[log X]
    gap = log(mu) - elog
    @test gap > 0
    @test isapprox(gap, log(7 / 4); atol=1e-12)

    # 2) exp は凸: E[exp(Y)] >= exp(E[Y])（lognormal の偏りの源）
    y = [-1.0, 0.0, 1.0]
    mu_y = E(y, p, identity)
    eexp = E(y, p, exp)
    @test isapprox(mu_y, 0.0; atol=1e-12)
    @test eexp > exp(mu_y)
    @test isapprox(exp(mu_y), 1.0; atol=1e-12)
    @test isapprox(eexp, (exp(-1) + 1 + exp(1)) / 3; atol=1e-12)

    # 3) 推定量バイアスの実例: E[X]=mu だが g(E[Xhat]) と E[g(Xhat)] はずれる。
    #    真値 mu=2 の不偏推定量 Xhat が {1,3} を等確率で取る（分散 1）。
    xhat = [1.0, 3.0]
    ph = [0.5, 0.5]
    mu_hat = E(xhat, ph, identity)
    @test isapprox(mu_hat, 2.0; atol=1e-12)
    # 凸関数 g(x)=x^2: E[Xhat^2] = 5 > 4 = (E[Xhat])^2。分散 = E[X^2]-E[X]^2。
    @test isapprox(E(xhat, ph, z -> z^2), 5.0; atol=1e-12)
    @test E(xhat, ph, z -> z^2) - mu_hat^2 == 1.0
    # 凹関数 g(x)=sqrt(x): E[sqrt(Xhat)] < sqrt(E[Xhat])。
    @test E(xhat, ph, sqrt) < sqrt(mu_hat)
    @test isapprox(E(xhat, ph, sqrt), (1 + sqrt(3)) / 2; atol=1e-12)

    # 4) 比/逆数の凸性: g(x)=1/x (x>0, 凸) なので E[1/Xhat] >= 1/E[Xhat]。
    xhat2 = [1.0, 2.0, 5.0]
    p2 = [0.2, 0.5, 0.3]
    mu2 = E(xhat2, p2, identity)
    einv = E(xhat2, p2, z -> 1 / z)
    @test einv > 1 / mu2
    @test isapprox(mu2, 2.7; atol=1e-12)
    @test isapprox(einv, 0.2 / 1 + 0.5 / 2 + 0.3 / 5; atol=1e-12)

    # 5) delta-method 二次近似: E[g(Xhat)] ~ g(mu) + 0.5*g''(mu)*Var(Xhat)。
    #    g(x)=exp(x), mu=0, Var=2/3 (y above)
    g2 = exp(mu_y) + 0.5 * exp(mu_y) * (2 / 3)
    @test isapprox(g2, 1 + 1 / 3; atol=1e-12)
    @test isapprox(eexp, g2; atol=0.04) # 小分散でなくてもオーダー一致の参考

    # より小さい分散で近似精度が上がる
    ys = [-0.1, 0.0, 0.1]
    mu_s = E(ys, p, identity)
    var_s = E(ys, p, z -> (z - mu_s)^2)
    eexp_s = E(ys, p, exp)
    approx_s = exp(mu_s) + 0.5 * exp(mu_s) * var_s
    @test isapprox(eexp_s, approx_s; atol=1e-5)

    # 6) Monte Carlo プラグインの注意: log(平均) は平均の log の一致推定量だが有限標本で上振れバイアス。
    #    E[log(mean(X_i))] <= log(E[mean(X_i)]) = log(mu)。平均の外側に log を置くと負バイアス。
    #    ここでは小標本の全列挙で確認。
    samples = [1.0, 4.0]
    ps = [0.5, 0.5]
    # n=2 の標本平均の分布: (1,1)=1,(1,4)=2.5,(4,1)=2.5,(4,4)=4
    means2 = [1.0, 2.5, 2.5, 4.0]
    pm2 = [0.25, 0.25, 0.25, 0.25]
    @test isapprox(E(means2, pm2, identity), 2.5; atol=1e-12) # 不偏
    @test E(means2, pm2, log) < log(E(means2, pm2, identity)) # log(mean) に負バイアス
    @test isapprox(E(means2, pm2, log), (log(1) + 2 * log(2.5) + log(4)) / 4; atol=1e-12)

    @printf("Jensen: AM=%.3f GM=%.3f gap=%.4f; E[exp(Y)]=%.4f > exp(E[Y])=%.3f; E[1/X]=%.4f > 1/E[X]=%.4f; log(mean_n=2) bias=%.4f\n",
            mu, exp(elog), gap, eexp, exp(mu_y), einv, 1 / mu2, E(means2, pm2, log) - log(E(means2, pm2, identity)))
end
