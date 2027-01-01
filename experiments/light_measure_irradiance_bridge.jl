# julia --startup-file=no experiments/light_measure_irradiance_bridge.jl
# FE->CG 橋渡し (光輸送の測度): 逆二乗・cos 減衰・立体角・面積⇔立体角 Jacobian・円盤光源の exact 輝度。
#
# レンダリング方程式/NEE は「面積測度」と「立体角測度」を行き来する。その核心 Jacobian は
#   dω = cosθ_y dA / r²  (面要素 dA が点から張る立体角; θ_y は面法線と光線の角)。
# 点光源 (光度 I [W/sr]) の放射照度は E = I cosθ_x / r²、等方点光源の全光束 Φ=4πI。
# 平行・同軸の一様円盤光源 (半径 R, 距離 h, 輝度 L) が軸上の点へ与える放射照度は exact で
#   E_disk = π L R²/(h²+R²)。
# 円盤が張る立体角は Ω_disk = 2π(1 - h/√(h²+R²))。
# 小さい円盤 R≪h で E≈LA/h² (点光源近似 I=LA)・Ω≈A/h² (A=πR²)。大きい円盤 R→∞ で E→πL
# (半球を埋める Lambertian 光源の放射照度 πL, cosine_hemisphere_is の π と一致)・Ω→2π。
# 注意: 有限円盤では点光源近似 LA/h² は E を過大評価する (外縁ほど遠く cos も効く)。
# 接続: area_light_triangle_sampling (面積 pdf 1/A)・nee_convergence/glass_nee_cost (NEE)・
#       cosine_hemisphere_is (π 正規化)・radiosity form factor。FE の放射測定・測度変換と同型。
using Test, Random, Printf

"Point-light irradiance [W/m^2]: intensity I, distance r, receiver incidence cosine cx."
point_irradiance(I, r, cx) = I*cx/(r*r)

"Solid angle subtended by an on-axis disk radius R at distance h."
disk_solid_angle(h, R) = 2π*(1 - h/sqrt(h*h + R*R))

"Exact on-axis irradiance from a uniform Lambertian disk emitter of radiance L."
disk_irradiance(h, R, L) = π*L*R*R/(h*h + R*R)

@testset "Light measures: inverse-square, solid angle, area-omega Jacobian, disk irradiance" begin
    I = 10.0
    # 逆二乗: 距離 2 倍で 1/4。cos 減衰: 60° で半分。
    @test point_irradiance(I, 1, 1.0) ≈ 10.0
    @test point_irradiance(I, 2, 1.0) ≈ 2.5
    @test point_irradiance(I, 2, 0.5) ≈ 1.25
    # エネルギー保存: 半径 r の球面上で E*面積 = 4πI (全光束)。
    for r in (1.0, 2.0, 5.0)
        E = point_irradiance(I, r, 1.0)
        @test E * 4π*r*r ≈ 4π*I atol=1e-9
    end

    # 立体角 Jacobian dω = cosθ_y dA/r² の数値锚点 (θ_y=60°)。
    dA, r, θy = 1e-4, 3.0, π/3
    dω = cos(θy)*dA/(r*r)
    @test dω ≈ 0.5e-4/9 atol=1e-15
    # 面積 pdf p_A=1/A から立体角 pdf への変換 p_ω = p_A r²/cosθ_y (中心では cos=1)。
    h, R = 2.0, 1.0
    A = π*R*R
    pA = 1/A
    pω_center = pA * (h*h) / 1.0
    @test pω_center ≈ h*h/A atol=1e-12
    @test pω_center ≈ 4/π atol=1e-12

    # 円盤立体角: 式と極限。
    @test disk_solid_angle(h, R) ≈ 2π*(1 - 2/sqrt(5)) atol=1e-12
    @test disk_solid_angle(1.0, 0.01) ≈ π*(0.01)^2 atol=1e-6     # 小円盤 Ω≈A/h²
    @test disk_solid_angle(1.0, 1e9) ≈ 2π atol=1e-7              # 無限円盤 → 半球

    # 円盤放射照度 exact と極限。
    L = 1.0
    E = disk_irradiance(h, R, L)
    @test E ≈ π/5 atol=1e-12                                     # π L R²/(h²+R²) = π/5
    @test disk_irradiance(1.0, 1e9, L) ≈ π*L atol=1e-6           # 全半球 → πL
    # 点光源近似 I=LA: LA/h² は有限円盤の E を過大評価し、差は π L R⁴/[h²(h²+R²)]。
    E_point = L*A/(h*h)
    @test E_point > E
    @test E_point - E ≈ π*L*R^4/(h*h*(h*h + R*R)) atol=1e-12

    # 固定 seed MC (面積一様 ρ=R√U) で円盤放射照度を確認。方位角は対称なので ρ のみ。
    rng = MersenneTwister(20270102)
    N = 300_000
    acc = 0.0
    for _ in 1:N
        ρ = R*sqrt(rand(rng))
        acc += L*h*h/(h*h + ρ*ρ)^2            # 被積分 f = L (h/r)^2 / r^2 = L h²/(h²+ρ²)²
    end
    E_mc = A * acc/N                            # E = ∫ f dA = A * E_area[f]
    @test E_mc ≈ E atol=0.01

    @printf("Light-measure bridge: disk Ω=%.4f sr, E_disk=%.5f (mc %.5f), point approx=%.5f (over); large-disk E→π=%.4f\n",
            disk_solid_angle(h,R), E, E_mc, E_point, π)
end
