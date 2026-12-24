# julia --startup-file=no experiments/stratified_variance_decomposition.jl
# 層化サンプリングの分散分解と Neyman 配分の exact core。
# Var(X)=E[Var(X|H)] + Var(E[X|H]) = within + between。
# 比例配分 n_h=n*w_h で Var = within/n (between を除去)。
# Neyman n_h ∝ w_h*sigma_h でさらに within を最小化: (Σ w_h sigma_h)^2/n。
using Test, Printf

@testset "Stratified sampling: variance decomposition and Neyman allocation" begin
    # 2 層: H=1 -> {0,2} (mean 1, var 1), H=2 -> {8,14} (mean 11, var 9), 各重み 1/2。
    w = (1//2, 1//2)
    mu_h = (1, 11)
    var_h = (1, 9)                 # 層内分散
    EX2_h = (2, 130)               # (0^2+2^2)/2=2, (8^2+14^2)/2=130

    mu = sum(w[i] * mu_h[i] for i in 1:2)
    EX2 = sum(w[i] * EX2_h[i] for i in 1:2)
    total = EX2 - mu^2
    within = sum(w[i] * var_h[i] for i in 1:2)
    between = sum(w[i] * (mu_h[i] - mu)^2 for i in 1:2)

    @test mu == 6
    @test EX2 == 66
    @test total == 30
    @test within == 5
    @test between == 25
    @test within + between == total                 # law of total variance

    # SRS (単純ランダム, n 本) と層化の分散。
    n = 100
    var_srs = total // n
    var_prop = within // n                          # 比例配分 n_h=n*w_h: between 消失
    @test var_srs == 3//10
    @test var_prop == 1//20
    @test var_prop < var_srs
    @test var_srs - var_prop == between // n        # 層化で除去される分散 = between/n

    # Neyman 配分: n_h = n * w_h*sigma_h / (Σ w_k*sigma_k)。
    sigma_h = (1, 3)
    denom = sum(w[i] * sigma_h[i] for i in 1:2)
    @test denom == 2
    n_neyman = (n * w[1] * sigma_h[1] // denom, n * w[2] * sigma_h[2] // denom)
    @test n_neyman == (25, 75)
    var_neyman = sum(w[i]^2 * var_h[i] // n_neyman[i] for i in 1:2)
    @test var_neyman == 1//25
    @test var_neyman == denom^2 // n                # (Σ w_h sigma_h)^2 / n
    @test var_neyman <= var_prop                    # Neyman <= proportional
    @test var_prop <= var_srs

    # 悪い配分 (高分散層を undersample) は比例より悪い。
    n_bad = (90, 10)
    var_bad = sum(w[i]^2 * var_h[i] // n_bad[i] for i in 1:2)
    @test var_bad > var_prop
    @test var_bad == 41//180

    @printf("total=%s within=%s between=%s | SRS=%.4f prop=%.4f Neyman=%.4f (n_h=%s)\n",
            string(total), string(within), string(between),
            Float64(var_srs), Float64(var_prop), Float64(var_neyman), string(n_neyman))
end
