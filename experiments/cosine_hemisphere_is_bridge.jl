# julia --startup-file=no experiments/cosine_hemisphere_is_bridge.jl
# FE->CG 橋渡し (直接照明/BSDF importance sampling 編): 拡散面の半球積分と
# cosine-weighted IS の完全ゼロ分散 exact/種固定 MC core。
#
# レンダリング方程式の直接拡散照明: 一様な放射輝度 L=1 の環境/面光源に対し、
# 半球 H 上の irradiance 積分 I=∫_H L cosθ dω = π。
#  (φ, μ=cosθ), dω=dφ dμ で μ∈[0,1]。
#  - 一様半球サンプリング pdf p_u=1/(2π): 推定量 f/p = 2π μ。μ~U[0,1] で
#    E=π, Var=π²/3 (E[μ]=1/2, E[μ²]=1/3)。
#  - cosine-weighted/BSDF サンプリング pdf p_c=μ/π: 推定量 f/p_c = μ/(μ/π)=π の定数、
#    平均 π・分散 0 (= 積分関数に密度を比例させる完全 IS; μ_cos=√U は逆 CDF, 密度 2μ)。
# FE の尤度比/RN・ゼロ分散 IS (zero_variance_is / esscher / rn_derivative_is)、逆変換 RN、
# free-flight collision の T/p=1/σ 相殺 (freeflight_collision_mc) と同じ完全相殺が、
# CG の直接照明・Lambert/BSDF・next-event estimation・light×BSDF MIS の基礎になる。
using Test, Printf, Random

# 一様面積半球サンプリング: μ=cosθ は [0,1] 一様 (φ は被積分関数に依らないので省略)。
uniform_hemisphere_estimator(rng; L=1.0) = 2π*L*rand(rng)

@testset "FE->CG bridge: diffuse hemisphere direct-light IS, uniform vs cosine-weighted" begin
    L = 1.0

    # --- 解析モーメント (Float64, 決定論): irradiance π, 一様 IS 分散 π²/3, cosine 完全 IS ---
    @test isapprox(π, 3.141592653589793; atol=1e-12)
    @test isapprox(2π*L*(1/2), π; atol=1e-12)                 # E[2π μ]=π
    @test isapprox((2π*L)^2*(1/3) - π^2, π^2/3; atol=1e-12)   # Var = 4π²/3 - π² = π²/3
    @test isapprox(π^2/3, 3.289868133696453; atol=1e-9)
    # cosine-weighted: pdf μ/π, LR f/p_c = μ/(μ/π)=π 一定 -> ゼロ分散。逆 CDF μ=√U。
    for U in (0.1, 0.5, 0.9)
        μc = sqrt(U)
        p_c = μc/π
        @test isapprox(μc/p_c, π*L; atol=1e-12)
    end

    # --- 種固定 MC: 一様半球推定量が π に収束し、解析分散 π²/3 を再現 ---
    rng = MersenneTwister(20261228)
    Npaths = 300_000
    s = [uniform_hemisphere_estimator(rng; L=L) for _ in 1:Npaths]
    m = sum(s)/Npaths
    v = sum((x-m)^2 for x in s)/(Npaths-1)
    se = sqrt(v/Npaths)

    @test abs(m - π) < 0.02                  # SE≈0.0033
    @test abs(v - π^2/3) < 0.05              # 解析分散 3.2899, 大 N で緩い閾値
    @test 0 < m < 2π*L

    @printf("Hemisphere direct-light IS: uniform MC mean=%.5f (exact pi=%.5f), var=%.4f (exact pi^2/3=%.4f), SE=%.5f; cosine-weighted score=pi constant var 0 (perfect IS)\n",
            m, π, v, π^2/3, se)
end
