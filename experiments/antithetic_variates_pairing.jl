# julia --startup-file=no experiments/antithetic_variates_pairing.jl
# Antithetic variates（対偶変量）の exact core。
# 金融の MC 価格推定と同じ構造で、CG のパストレースでも一様乱数 U と 1-U（または反射）
# をペアにすると、単調被積分関数で負の共分散が生まれ分散が半減以下になる。
# Common Random Numbers (CRN) が「差分の分散」を下げるのに対し、antithetic は
# 「平均の分散」を下げる。pairing が単調でないと逆効果にもなりうる。
using Test, Printf

# 一様離散点で E[f] を近似する toy（U = k/m）
uniform_points(m) = [(2k - 1) / (2m) for k in 1:m]

mean_est(f, us) = sum(f(u) for u in us) / length(us)

function antithetic_mean(f, us)
    # us は [0,0.5] 側の点を想定し、1-u とペア
    m = length(us)
    return sum((f(u) + f(1 - u)) / 2 for u in us) / m
end

function mc_var_estimator(f, m)
    # m 点の単純平均の分散 proxy: Var(f(U))/m を離散一様近似で
    us = uniform_points(m)
    vals = [f(u) for u in us]
    mu = sum(vals) / m
    return sum((v - mu)^2 for v in vals) / m / m
end

function antithetic_var_estimator(f, mhalf)
    # mhalf ペア = m 点相当
    us = uniform_points(mhalf) .* 0.5 # [0,0.5] side representative
    us = [(2k - 1) / (4mhalf) for k in 1:mhalf] # in (0,0.5)
    pairs = [ (f(u) + f(1 - u)) / 2 for u in us ]
    mu = sum(pairs) / mhalf
    var_pair = sum((v - mu)^2 for v in pairs) / mhalf
    return var_pair / mhalf
end

@testset "Antithetic variates: monotone integrands reduce variance" begin
    # 1) 単調関数 f(u)=u^2。E[f]=1/3。
    f = u -> u^2
    exact = 1 / 3
    m = 1000
    us = uniform_points(m)
    @test isapprox(mean_est(f, us), exact; atol=1e-3)

    # antithetic: (f(u)+f(1-u))/2 の分散が f(u) 単体より小さい。
    # 解析: Cov(U^2,(1-U)^2) = E[U^2(1-U)^2] - E[U^2]E[(1-U)^2]
    eu2 = 1 / 3
    e1mu2 = 1 / 3
    eu2_1mu2 = 1 / 30 # ∫_0^1 u^2(1-u)^2 du = B(3,3)=2!2!/5!=1/30
    cov_anti = eu2_1mu2 - eu2 * e1mu2
    @test isapprox(cov_anti, 1 / 30 - 1 / 9; atol=1e-12)
    @test cov_anti < 0

    var_f = 4 / 45 # Var(U^2)=E[U^4]-E[U^2]^2=1/5-1/9=4/45
    @test isapprox(var_f, 1 / 5 - 1 / 9; atol=1e-12)
    var_pair = (var_f + var_f + 2 * cov_anti) / 4 # Var((f(U)+f(1-U))/2)
    var_avg2_indep = var_f / 2 # 2 independent samples average
    @test var_pair < var_avg2_indep
    @test isapprox(var_pair, (2 * var_f + 2 * cov_anti) / 4; atol=1e-12)

    # 離散近似でも antithetic の方が分散が小さい
    v_ind = mc_var_estimator(f, 100)
    v_anti = antithetic_var_estimator(f, 50) # same total 100 evals
    @test v_anti < v_ind

    # 2) 線形 f(u)=u は完全相殺: (u + (1-u))/2 = 0.5 常に。
    g = u -> u
    us2 = [(2k - 1) / 200 for k in 1:50]
    pairs = [(g(u) + g(1 - u)) / 2 for u in us2]
    @test all(isapprox(v, 0.5; atol=1e-12) for v in pairs)
    @test isapprox(sum(pairs) / length(pairs), 0.5; atol=1e-12)

    # 3) 対称関数 f(u)=u*(1-u) は antithetic が同値（f(u)==f(1-u)）で利得なし。
    h = u -> u * (1 - u)
    cov_sym = 0.0 # Cov(h(U),h(1-U)) = Var(h(U)) since identical
    @test isapprox((h(0.2)), h(0.8); atol=1e-12)
    # ペア平均は h(u) そのものなので分散は独立2点平均より悪い（相関+1）
    var_h = 1 / 30 - (1 / 6)^2 # E[U^2(1-U)^2]-E[U(1-U)]^2 = 1/30 - 1/36
    var_pair_sym = (var_h + var_h + 2 * var_h) / 4 # = var_h
    var_ind_sym = var_h / 2
    @test var_pair_sym > var_ind_sym

    # 4) 非単調で逆効果になりうる例: f(u)=sin(2πu) は f(1-u)=-f(u) でペア平均が 0。
    s = u -> sin(2pi * u)
    us3 = [(2k - 1) / 200 for k in 1:50]
    @test all(abs((s(u) + s(1 - u)) / 2) < 1e-12 for u in us3)
    # 平均自体は 0 で正しいが、推定量の分布が潰れる（この例ではたまたま真値一致）。

    @printf("Antithetic: monotone u^2 gives Cov=%.5f<0, pairVar=%.6f < indepAvgVar=%.6f; linear exact cancel; symmetric no gain (pairVar=%.6f > indep=%.6f)\n",
            cov_anti, var_pair, var_avg2_indep, var_pair_sym, var_ind_sym)
end
