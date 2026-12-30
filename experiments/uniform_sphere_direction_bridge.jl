# julia --startup-file=no experiments/uniform_sphere_direction_bridge.jl
# FE->CG 橋渡し (方向/環境サンプリング): 一様球面 S² 方向の逆 CDF サンプリング exact/MC。
#
# 環境マップ・遠方/球面光源・等方体積 phase・isotropic 散乱の基礎。一様立体角 pdf=1/(4π)。
# 2 独立 U1,U2~U(0,1) から cosθ=z=1-2U1 ([-1,1] 一様), φ=2πU2, sinθ=√(1-z²):
#   (x,y,z) = (sinθ cosφ, sinθ sinφ, cosθ)
# 球面調和の対称性から E[x]=E[y]=E[z]=0, E[z²]=1/3, x²+y²+z²=1, 共分散 0。
# 逆 CDF/RN 変換で、cosine-weighted 半球 (Lambert/BSDF, μ=√U)・HG 異方性 phase (g=0 等方 μ=1-2u)・
# thin-lens 円盤 (カメラ開口)・三角形面光源 (面積) とは別の「全立体角・一様方向」サンプラ。
# QMC/stratified/antithetic で方向サンプルを相関化すると分散が下がる (並行 wave の qmc/pixel 系)。
# 注意: 一様等方の toy。環境マップ importance sampling・球面光源の立体角・GGX/異方性・MIS/BDPT・
# 実トレーサ/クラウド実測は別。Julia 1.13.5 フルパス --startup-file=no。
using Test, Printf, Random

# 一様球面 S² サンプル (逆 CDF): (x,y,z), z=cosθ。
function uniform_sphere(u1, u2)
    z = 1 - 2*u1
    st = sqrt(max(0.0, 1 - z*z))   # 極での浮動小数点負値を安全側に
    phi = 2π*u2
    return st*cos(phi), st*sin(phi), z
end

@testset "Uniform sphere: inverse-CDF deterministic mapping and solid-angle pdf" begin
    # 極: u1=0 -> z=+1, u1=1 -> z=-1; 赤道 u1=1/2 -> z=0。
    @test uniform_sphere(0.0, 0.0)[3] ≈ 1.0 atol=1e-12
    @test uniform_sphere(1.0, 0.0)[3] ≈ -1.0 atol=1e-12
    @test uniform_sphere(0.5, 0.0)[3] ≈ 0.0 atol=1e-12

    # 赤道・φ=π (u1=1/2, u2=1/2): θ=π/2, φ=π -> (x,y,z)=(-1, ~0, 0), 単位球。
    x, y, z = uniform_sphere(0.5, 0.5)
    @test isapprox(x, -1.0; atol=1e-12)
    @test isapprox(y, 0.0; atol=1e-12)
    @test isapprox(z, 0.0; atol=1e-12)
    @test isapprox(x*x + y*y + z*z, 1.0; atol=1e-12)

    # 一様立体角 pdf = 1/(4π), 4π pdf = 1。
    @test isapprox(1/(4π), 0.07957747154594767; atol=1e-12)
    @test isapprox(4π*(1/(4π)), 1.0; atol=1e-12)
end

@testset "Uniform sphere: seeded MC isotropy moments" begin
    rng = MersenneTwister(20261236)
    N = 300_000
    sx = sy = sz = sz2 = sr2 = 0.0
    for _ in 1:N
        x, y, z = uniform_sphere(rand(rng), rand(rng))
        sx += x; sy += y; sz += z
        sz2 += z*z
        sr2 += x*x + y*y + z*z
    end
    mx, my, mz = sx/N, sy/N, sz/N
    mz2, mr2 = sz2/N, sr2/N

    @test abs(mx) < 0.01 && abs(my) < 0.01 && abs(mz) < 0.01
    @test abs(mz2 - 1/3) < 0.02
    @test abs(mr2 - 1.0) < 0.01

    @printf("Uniform sphere bridge: pdf=1/(4pi); MC N=%d mean=(%.4f,%.4f,%.4f) ~0, E[z^2]=%.4f (exact 1/3), E[r^2]=%.4f (exact 1)\n",
            N, mx, my, mz, mz2, mr2)
end
