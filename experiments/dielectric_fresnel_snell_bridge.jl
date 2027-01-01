# julia --startup-file=no experiments/dielectric_fresnel_snell_bridge.jl
# FE->CG 橋渡し (誘電体界面): Snell の法則・Fresnel 反射率・Schlick 近似・全反射・エネルギー保存を exact 锚点で。
#
# レイトレーサのガラス/水/誘電体 BSDF は、界面で反射と屈折に分岐し Fresnel 重みでスループットを割る。
# 本コアは角度・屈折率の決定論的物理を検算する (RNG なし)。
#   Snell: η_i sinθ_i = η_t sinθ_t。
#   Fresnel (非偏光): R_s=[(η_i c_i-η_t c_t)/(η_i c_i+η_t c_t)]^2,
#                     R_p=[(η_t c_i-η_i c_t)/(η_t c_i+η_i c_t)]^2, R=(R_s+R_p)/2。
#   垂直入射 R0=((η_i-η_t)/(η_i+η_t))^2 (空気→ガラス 1.5 で 0.04)。
#   Brewster 角 tanθ_B=η_t/η_i で R_p=0。
#   全反射 (η_i>η_t): sinθ_i>η_t/η_i で R=1。臨界角 sinθ_c=η_t/η_i (ガラス→空気で asin(2/3)≈41.81°)。
#   Schlick: R≈R0+(1-R0)(1-cosθ)^5。
#   エネルギー保存 (無損失): s 偏波のパワー透過 T_s=(η_t c_t)/(η_i c_i) t_s^2,
#                     t_s=2η_i c_i/(η_i c_i+η_t c_t), で R_s+T_s=1。
# 接続: phong_lobe (光沢) / microfacet GGX (粗い誘電体, 別大規模コア) / rr_path (分岐・露西亜ン輪盤) /
#       area_light と NEE (solid angle 測度)。FE の境界条件・確率的分岐と同型。
using Test, Printf

"Fresnel coefficients at incidence theta_i (radians). Returns (Rs,Rp,R,cos_t,sin_t,tir)."
function fresnel(η_i, η_t, θ_i)
    c_i = cos(θ_i); s_i = sin(θ_i)
    s_t = (η_i/η_t)*s_i
    if s_t > 1 + 1e-12                      # 全反射
        return (1.0, 1.0, 1.0, 0.0, s_t, true)
    end
    s_t = min(s_t, 1.0)
    c_t = sqrt(max(0.0, 1 - s_t*s_t))
    Rs = ((η_i*c_i - η_t*c_t)/(η_i*c_i + η_t*c_t))^2
    Rp = ((η_t*c_i - η_i*c_t)/(η_t*c_i + η_i*c_t))^2
    return (Rs, Rp, (Rs+Rp)/2, c_t, s_t, false)
end

"Schlick approximation for unpolarized reflectance."
schlick(η_i, η_t, c_i) = ((η_i-η_t)/(η_i+η_t))^2 + (1 - ((η_i-η_t)/(η_i+η_t))^2)*(1-c_i)^5

"s-polarized power transmittance (includes flux/impedance factor)."
function transmittance_s(η_i, η_t, c_i, c_t)
    t_s = 2η_i*c_i/(η_i*c_i + η_t*c_t)
    return (η_t*c_t)/(η_i*c_i) * t_s^2
end

@testset "Dielectric interface: Snell, Fresnel anchors, Schlick, TIR, energy" begin
    ηa, ηg = 1.0, 1.5

    # 垂直入射: R0=0.04, Rs=Rp=R, Schlick も一致。
    Rs0, Rp0, R0, ct0, st0, tir0 = fresnel(ηa, ηg, 0.0)
    @test !tir0
    @test ct0 ≈ 1.0 atol=1e-12
    @test Rs0 ≈ Rp0 atol=1e-12
    @test Rp0 ≈ R0 atol=1e-12
    @test R0 ≈ 0.04 atol=1e-12
    @test schlick(ηa, ηg, 1.0) ≈ 0.04 atol=1e-12

    # Snell: 30° 入射で sin_t=1/3。
    θ = π/6
    _, _, _, c_t, s_t, _ = fresnel(ηa, ηg, θ)
    @test s_t ≈ 1/3 atol=1e-12
    @test ηa*sin(θ) ≈ ηg*s_t atol=1e-12
    @test c_t ≈ sqrt(8/9) atol=1e-12

    # Brewster 角 (空気→ガラス atan1.5≈56.31°) で Rp=0。
    θB = atan(ηg/ηa)
    RsB, RpB, RB, _, _, _ = fresnel(ηa, ηg, θB)
    @test θB ≈ 0.982793723 atol=1e-6
    @test RpB ≈ 0.0 atol=1e-12
    @test RsB > 0.0
    @test RB ≈ RsB/2 atol=1e-12

    # Schlick は端点一致 + 0..80° で exact に近い (ガラスでは誤差 ~1% 程度)。
    @test schlick(ηa, ηg, 0.0) ≈ 1.0 atol=1e-12          # grazing cos=0 -> 1
    maxerr = 0.0
    for k in 0:16
        θi = (k/16)*(π/2*0.9)                            # 0..81°
        _, _, Re, _, _, _ = fresnel(ηa, ηg, θi)
        Rs = schlick(ηa, ηg, cos(θi))
        maxerr = max(maxerr, abs(Rs-Re))
        @test 0.0 <= Re <= 1.0
    end
    @test maxerr < 0.05   # Schlick は近似。n=1.5 では高角側 (81°) で最大 ~0.026 の絶対誤差、端点は一致

    # 粗い単調順序: R(0) < R(60°) < R(89°) < 1。
    _, _, R60, _, _, _ = fresnel(ηa, ηg, π/3)
    _, _, R89, _, _, _ = fresnel(ηa, ηg, 89*π/180)
    @test 0.04 < R60 < R89 < 1.0
    # ほぼ grazing (cos=1e-4) で R→1。
    _, _, Rg, _, _, _ = fresnel(ηa, ηg, acos(1e-4))
    @test Rg > 0.99

    # エネルギー保存 (s 偏波): 空気→ガラスの複数角 + ガラス→空気の臨界未満。
    for (η_i, η_t, θi) in ((1.0,1.5,0.0),(1.0,1.5,π/6),(1.0,1.5,π/4),(1.5,1.0,π/6))
        Rs, _, _, c_t, _, tir = fresnel(η_i, η_t, θi)
        @test !tir
        Ts = transmittance_s(η_i, η_t, cos(θi), c_t)
        @test Rs + Ts ≈ 1.0 atol=1e-12
    end

    # 全反射 (ガラス→空気): 臨界角 asin(2/3)≈41.81°、臨界以上で R=1。
    ηi, ηt = 1.5, 1.0
    θc = asin(ηt/ηi)
    @test θc ≈ 0.729727656 atol=1e-6
    _, _, Rc, _, _, tirc = fresnel(ηi, ηt, θc)
    @test Rc ≈ 1.0 atol=1e-10
    _, _, R60g, _, _, tir60 = fresnel(ηi, ηt, π/3)       # 60° > 41.8°
    @test tir60 && R60g == 1.0
    Rs30g, _, R30g, c_t30, _, tir30 = fresnel(ηi, ηt, π/6)    # 30° < 臨界
    @test !tir30 && R30g < 1.0
    @test Rs30g + transmittance_s(ηi, ηt, cos(π/6), c_t30) ≈ 1.0 atol=1e-12

    @printf("Dielectric bridge: glass R0=%.4f, Brewster Rp=0@%.2f deg, critical=%.2f deg, R(60 air->glass)=%.4f, Schlick maxerr=%.4f\n",
            R0, rad2deg(θB), rad2deg(θc), R60, maxerr)
end
