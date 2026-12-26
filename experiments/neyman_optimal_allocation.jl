# julia --startup-file=no experiments/neyman_optimal_allocation.jl
# Neyman 配分（層化サンプリングの最適配分）の exact core。
# 金融の層別サンプリング/リスク層別見積りと同じ構造で、CG の MLMC レベル配分・
# 画素/タイル層別サンプリングで「どの層に何本打つか」をコスト込みで最適化する。
# mlmc_allocation 系の既存知見（sqrt(v/c)）を層化推定の古典形で固定する。
using Test, Printf

# 層 h: 重み w_h, 条件分散 sigma_h^2, 1サンプルコスト c_h
# 推定量: mu_hat = sum_h w_h * Xbar_h
# Var(mu_hat) = sum_h w_h^2 * sigma_h^2 / n_h,  Cost = sum_h c_h * n_h
# Neyman (cost-aware): n_h ∝ w_h * sigma_h / sqrt(c_h)

function var_stratified(w, sigma2, n)
    return sum(w[h]^2 * sigma2[h] / n[h] for h in eachindex(w))
end

function cost_total(c, n)
    return sum(c[h] * n[h] for h in eachindex(c))
end

function neyman_allocation(w, sigma2, c, budget)
    # 連続緩和の最適配分（実数）。整数化は別。
    scores = [w[h] * sqrt(sigma2[h]) / sqrt(c[h]) for h in eachindex(w)]
    denom = sum(sqrt(c[h]) * w[h] * sqrt(sigma2[h]) for h in eachindex(w))
    return [budget * scores[h] / denom for h in eachindex(w)]
end

function uniform_allocation(H, budget, c)
    # コスト均等ではなく本数均等
    n_each = budget / sum(c) * 1.0 # not right if costs differ; use equal counts by budget share
    # equal counts: n_h = N, sum c_h*N = budget
    N = budget / sum(c)
    return fill(N, H)
end

function proportional_allocation(w, budget, c)
    # n_h ∝ w_h / c_h in cost? standard proportional: n_h = N*w_h
    # total cost = N*sum(c_h*w_h) = budget
    N = budget / sum(c[h] * w[h] for h in eachindex(w))
    return [N * w[h] for h in eachindex(w)]
end

@testset "Neyman optimal allocation for stratified Monte Carlo" begin
    # 3層: レベル/タイル層。層2が重く分散も高い。
    w = [0.5, 0.3, 0.2]
    sigma2 = [1.0, 4.0, 9.0]   # std 1,2,3
    sigma = sqrt.(sigma2)
    c = [1.0, 1.0, 1.0]        # 等コスト
    budget = 120.0

    n_opt = neyman_allocation(w, sigma2, c, budget)
    n_uni = uniform_allocation(length(w), budget, c)
    n_prop = proportional_allocation(w, budget, c)

    @test isapprox(sum(c .* n_opt), budget; atol=1e-10)
    @test isapprox(sum(c .* n_uni), budget; atol=1e-10)
    @test isapprox(sum(c .* n_prop), budget; atol=1e-10)

    v_opt = var_stratified(w, sigma2, n_opt)
    v_uni = var_stratified(w, sigma2, n_uni)
    v_prop = var_stratified(w, sigma2, n_prop)

    @test v_opt <= v_uni + 1e-12
    @test v_opt <= v_prop + 1e-12

    # 等コスト Neyman: n_h ∝ w_h*sigma_h
    scores = w .* sigma
    @test isapprox(n_opt[1] / n_opt[2], scores[1] / scores[2]; atol=1e-12)
    @test isapprox(n_opt[2] / n_opt[3], scores[2] / scores[3]; atol=1e-12)

    # 比率確認: (0.5*1):(0.3*2):(0.2*3)=0.5:0.6:0.6 = 5:6:6
    @test isapprox(n_opt[1], 120 * 5 / 17; atol=1e-10)
    @test isapprox(n_opt[2], 120 * 6 / 17; atol=1e-10)
    @test isapprox(n_opt[3], 120 * 6 / 17; atol=1e-10)

    # 2) コストが異なる場合: n_h ∝ w_h*sigma_h/sqrt(c_h)。
    c2 = [1.0, 4.0, 1.0] # 層2は高コスト
    budget2 = 100.0
    n_opt2 = neyman_allocation(w, sigma2, c2, budget2)
    n_uni2 = uniform_allocation(length(w), budget2, c2)
    @test isapprox(sum(c2 .* n_opt2), budget2; atol=1e-10)
    @test var_stratified(w, sigma2, n_opt2) <= var_stratified(w, sigma2, n_uni2) + 1e-12
    # 層2は高コストなので等コスト時より減る
    # normalize to same total count scale not meaningful; compare ratio
    ratio2 = (w[2] * sigma[2] / sqrt(c2[2])) / (w[1] * sigma[1] / sqrt(c2[1]))
    ratio1 = (w[2] * sigma[2] / sqrt(c[2])) / (w[1] * sigma[1] / sqrt(c[1]))
    @test ratio2 < ratio1
    @test isapprox(n_opt2[2] / n_opt2[1], ratio2; atol=1e-12)

    # 3) Lagrange/KKT 的摂動: 最適から少しずらすと分散が悪化（予算一定）。
    #    n1+=d, n3-=d*c1/c3 相当（等コストなら n1+=d,n3-=d）
    d = 2.0
    n_pert = copy(n_opt)
    n_pert[1] += d
    n_pert[3] -= d
    @test isapprox(sum(c .* n_pert), budget; atol=1e-10)
    @test var_stratified(w, sigma2, n_pert) >= v_opt - 1e-12

    @printf("Neyman: opt n=[%.2f,%.2f,%.2f] (5:6:6) Var opt=%.6f uni=%.6f prop=%.6f; cost-aware ratio n2/n1 drops from %.3f to %.3f when c2 rises\n",
            n_opt[1], n_opt[2], n_opt[3], v_opt, v_uni, v_prop, ratio1, ratio2)
end
