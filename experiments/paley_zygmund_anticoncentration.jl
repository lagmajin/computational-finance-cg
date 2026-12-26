# julia --startup-file=no experiments/paley_zygmund_anticoncentration.jl
# Paley-Zygmund（第2モーメント法 / 反集中）不等式の exact core。
# 金融の裾リスク・大損失の「無視できない確率」下限と同じ構造で、CG の firefly/outlier が
# 「ほとんど 0 だが稀に巨大」というときに、平均以上の寄与が出る確率の下限を与える。
# Hoeffding/Bernstein が上側集中（外れにくさ）を与えるのに対し、Paley-Zygmund は
# 反集中（一定以上が出る確率はゼロでない）を与える。tail_risk_floor.jl の miss 確率とも補完的。
using Test, Printf

# 離散非負確率変数 Z: values z_i, probs p_i
expectation(z, p) = sum(p[i] * z[i] for i in eachindex(z))
second_moment(z, p) = sum(p[i] * z[i]^2 for i in eachindex(z))
prob_ge(z, p, t) = sum(p[i] for i in eachindex(z) if z[i] >= t)

# Paley-Zygmund: Z >= 0, 0 <= theta <= 1,
# P(Z > theta * E[Z]) >= (1-theta)^2 * E[Z]^2 / E[Z^2].
# (theta*E[Z] で 0 になる自明ケースを除く)
function paley_zygmund_lower_bound(z, p, theta)
    mu = expectation(z, p)
    ez2 = second_moment(z, p)
    return (1 - theta)^2 * mu^2 / ez2
end

@testset "Paley-Zygmund anti-concentration lower bound" begin
    # 1) firefly 分布: 99% が 0、1% が 100。mu=1, E[Z^2]=100, CV^2=99。
    z = [0.0, 100.0]
    p = [0.99, 0.01]
    mu = expectation(z, p)
    ez2 = second_moment(z, p)
    @test isapprox(mu, 1.0; atol=1e-12)
    @test isapprox(ez2, 100.0; atol=1e-12)

    # theta=0: P(Z>0) >= mu^2/E[Z^2] = 1/100 = 0.01。実際はちょうど 0.01。
    lb0 = paley_zygmund_lower_bound(z, p, 0.0)
    @test isapprox(lb0, 0.01; atol=1e-12)
    @test isapprox(prob_ge(z, p, 0.0 + eps()), lb0; atol=1e-12) # 等号に近い（2点分布）

    # theta=1/2: P(Z > 0.5) >= (1/2)^2 * 1/100 = 1/400 = 0.0025。実際は 0.01。
    lb05 = paley_zygmund_lower_bound(z, p, 0.5)
    @test isapprox(lb05, 0.0025; atol=1e-12)
    @test prob_ge(z, p, 0.5 + eps()) >= lb05 - 1e-12
    @test isapprox(prob_ge(z, p, 0.5 + eps()), 0.01; atol=1e-12)

    # 任意 theta で不等式が成立
    for theta in 0.0:0.05:0.99
        lb = paley_zygmund_lower_bound(z, p, theta)
        actual = prob_ge(z, p, theta * mu + 1e-12) # P(Z > theta*mu)
        @test actual >= lb - 1e-12
        @test lb >= 0.0
    end

    # 2) もう少し裾のある分布: 0.98,0.01,0.01 on {0,10,200}
    z2 = [0.0, 10.0, 200.0]
    p2 = [0.98, 0.01, 0.01]
    mu2 = expectation(z2, p2)
    ez22 = second_moment(z2, p2)
    @test isapprox(mu2, 2.1; atol=1e-12)
    for theta in 0.0:0.1:0.9
        lb = (1 - theta)^2 * mu2^2 / ez22
        actual = prob_ge(z2, p2, theta * mu2 + 1e-12)
        @test actual >= lb - 1e-12
    end

    # 3) 一様/平坦分布では下限は緩くなる（CV が小さいほど mu^2/E[Z^2] は大きい）。
    z3 = [1.0, 2.0, 3.0, 4.0]
    p3 = fill(0.25, 4)
    mu3 = expectation(z3, p3)
    ez23 = second_moment(z3, p3)
    cv2_firefly = ez2 / mu^2 - 1
    cv2_flat = ez23 / mu3^2 - 1
    @test cv2_firefly > cv2_flat
    @test paley_zygmund_lower_bound(z, p, 0.0) < paley_zygmund_lower_bound(z3, p3, 0.0)

    # 4) 解釈: P(Z >= theta*mu) >= (1-theta)^2/(1+CV^2)。
    for (zz, pp) in ((z, p), (z2, p2), (z3, p3))
        mu_ = expectation(zz, pp)
        ez2_ = second_moment(zz, pp)
        cv2 = ez2_ / mu_^2 - 1
        for theta in (0.0, 0.3, 0.7)
            lb = paley_zygmund_lower_bound(zz, pp, theta)
            @test isapprox(lb, (1 - theta)^2 / (1 + cv2); atol=1e-12)
        end
    end

    @printf("Paley-Zygmund: firefly mu=%.2f E[Z^2]=%.1f CV^2=%.1f -> P(Z>0) >= %.4f (actual %.4f), P(Z>0.5mu) >= %.4f; flat CV^2=%.3f gives P(Z>0) >= %.4f\n",
            mu, ez2, cv2_firefly, lb0, prob_ge(z, p, eps()), lb05, cv2_flat, paley_zygmund_lower_bound(z3, p3, 0.0))
end
