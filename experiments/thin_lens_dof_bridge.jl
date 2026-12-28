# julia --startup-file=no experiments/thin_lens_dof_bridge.jl
# FE->CG 橋渡し (カメラ/光学 MC 編): 薄レンズ被写界深度 (thin-lens DOF) と
# アパーチャ円盤サンプリングの exact/種固定 MC core。
#
# ピンホールではなく有限半径 R のレンズを持つカメラ。レンズ上の点を円盤から MC サンプルし、
# 焦点面 f 上の点を通る光線を追うと、焦点から外れた距離 z のシーン点はボケ円 (circle of
# confusion) を作る。単純な相似・CoC 近似で defocus 半径 b(z,R,f)=R*|z-f|/z: z=f で 0、
# R=0 (ピンホール) で 0、R と相対 defocus |z-f|/z に比例。R を絞るとボケが小さくなり
# 被写界深度が深くなる。
#
# 円盤一様面積サンプリング: r=R sqrt(U1), theta=2π U2。面積 pdf=1/(πR²), 極座標 Jacobian r。
# E[x]=E[y]=0, E[r²]=R²/2, E[x²]=E[y²]=R²/4。正方形 [-R,R]² からの棄却法採択率 π/4。
# FE/MC 対応: 面積測度・逆変換 RN・pdf/IS 相殺・幾何確率 (π/4)・アパーチャ上の QMC/CRN/
# 層化 (qmc/antithetic/stratified 系)。cosine_hemisphere_is (角度/面積サンプリング)・
# freeflight_collision (逆変換 Exp) と同じ逆 CDF/確率密度の骨格。camera_pair_roulette は
# 経路の RR 打ち切りでレンズ光学とは別。
using Test, Printf, Random

# 薄レンズ相似近似の defocus/blur 半径 (Rational exact)。
defocus_radius(R, z, f) = R*abs(z-f)/z

# 一様円盤サンプル (極座標・面積一様): (x,y,r)。
function disk_sample(rng, R)
    r = R*sqrt(rand(rng))
    th = 2π*rand(rng)
    return r*cos(th), r*sin(th), r
end

@testset "Thin-lens DOF: exact defocus geometry and aperture disk moments" begin
    f = 10//1

    # 焦点面 z=f ではボケ 0; ピンホール R=0 でも 0。
    @test defocus_radius(1//1, f, f) == 0
    @test defocus_radius(0//1, 2//1, f) == 0

    # 相似比: 近く z=2 は |2-10|/2=4 で b=4R、遠く z=20 は 10/20=1/2 で b=R/2。
    @test defocus_radius(1//1, 2//1, f) == 4
    @test defocus_radius(1//1, 20//1, f) == 1//2
    # 近 defocus が遠 defocus より大きく、R に単調 (絞るとボケ減少)。
    @test defocus_radius(1//1, 2//1, f) > defocus_radius(1//1, 20//1, f) > 0
    @test defocus_radius(2//1, 2//1, f) > defocus_radius(1//1, 2//1, f)

    # 円盤の解析モーメント (Float64 決定論): 面積 πR², E[r²]=R²/2, E[x²]=R²/4, 棄却率 π/4。
    R = 1.0
    @test isapprox(π*R^2, π; atol=1e-12)
    @test isapprox(R^2/2, 0.5; atol=1e-12)
    @test isapprox(R^2/4, 0.25; atol=1e-12)
    @test isapprox(π*R^2/(2R)^2, π/4; atol=1e-12)   # 正方形棄却サンプリングの採択率
end

@testset "Thin-lens DOF: seeded MC disk sampling converges to analytic moments" begin
    rng = MersenneTwister(20261229)
    Npaths = 300_000
    R = 1.0
    sx = sy = sr2 = 0.0
    for _ in 1:Npaths
        x, y, r = disk_sample(rng, R)
        sx += x; sy += y; sr2 += r*r
    end
    mx, my, mr2 = sx/Npaths, sy/Npaths, sr2/Npaths
    @test abs(mx) < 0.01                 # SE≈0.0009
    @test abs(my) < 0.01
    @test abs(mr2 - 0.5) < 0.01         # r²=R² U, 平均 R²/2, SE≈0.0005
    @printf("Thin-lens DOF disk MC: mean=(%.5f,%.5f) ~0, mean r^2=%.5f (exact 0.5), N=%d, R=%.1f; defocus b=R|z-f|/z, b(f)=0, stopping down reduces blur/CoC\n",
            mx, my, mr2, Npaths, R)
end
