# julia --startup-file=no experiments/greeks_pathwise_lrm.jl
# ギリシャ感度の exact core: (1) 開口 NEE 解析値の pathwise 微分、
# (2) 離散分布の尤度比法 (LRM/スコア関数) 恒等式。
using Test, Printf

# 床点の開口狙い解析値 I = rho*E*rh^2/(h^2+rh^2) (研究ノートの検証済み式)。
hole_value(rho, E, rh, h) = rho*E*rh^2 / (h^2 + rh^2)
# dI/drh (pathwise/closed form)。
hole_d_rh(rho, E, rh, h) = 2*rho*E*rh*h^2 / (h^2 + rh^2)^2

@testset "Pathwise Greek of analytic hole value" begin
    rho, E, h = 4//5, 1, 9//10
    for rh in (3//50, 3//25, 6//25)
        I = hole_value(rho, E, rh, h)
        d = hole_d_rh(rho, E, rh, h)
        @test I > 0
        @test d > 0
        # 中心有限差分と一致 (Float64)。
        eps = 1e-6
        fd = (hole_value(Float64(rho), E, Float64(rh)+eps, Float64(h)) -
              hole_value(Float64(rho), E, Float64(rh)-eps, Float64(h))) / (2eps)
        @test isapprox(Float64(d), fd; rtol=1e-8)
    end
    # rh -> 0 で感度 0、rh が大きくなると開口が床を覆い飽和。
    @test hole_d_rh(rho, E, 0, h) == 0
end

# Bernoulli X~Bernoulli(p), f(X)=X: E[f]=p, d/dp E[f]=1。
# スコア s(x)=x/p - (1-x)/(1-p)。E[f s] = 1 (LRM)、E[s]=0。
score(x, p) = x/p - (1-x)/(1-p)

@testset "Likelihood-ratio score identity (Bernoulli)" begin
    p = 3//10
    s1 = score(1, p)   # 1/p
    s0 = score(0, p)   # -1/(1-p)
    @test s1 == 10//3
    @test s0 == -10//7
    # E[X s(X)] = p * (1 * 1/p) = 1。
    @test p * (1 * s1) + (1-p) * (0 * s0) == 1
    # E[s] = p(1/p) + (1-p)(-1/(1-p)) = 0。
    @test p*s1 + (1-p)*s0 == 0
    # 一般 f: E[f(X) s(X)] = d/dp E[f] の離散 core を f=X^2 でも確認 (E[X^2]=p)。
    # X^2=X (Bernoulli) なので同じく 1。
    @test p * (1^2 * s1) + (1-p) * (0^2 * s0) == 1
    @printf("hole greeks finite-diff OK; Bernoulli LRM E[X score]=1, E[score]=0\n")
end
