# julia --startup-file=no experiments/box_muller_gaussian_bridge.jl
# FE->CG/MC 橋渡し (正規サンプリング・逆変換): Box-Muller 変換の exact モーメントと種固定 MC。
#
# 独立 U1,U2~U(0,1) から独立標準正規を2個:
#   R2 = -2 ln U1,  theta = 2π U2
#   Z0 = sqrt(R2) cos θ,  Z1 = sqrt(R2) sin θ
# 回転対称性から E[Z0]=E[Z1]=0, Var=E[Z^2]=1, Cov(Z0,Z1)=0, Z0⊥Z1 (joint 密度が因数分解)。
# -2 ln U1 は Exp(rate 1/2) の逆変換で、free-flight/Beer-Lambert の -ln U/σ と同じ逆 CDF 原始関数。
# レンダリング/MC では MLT/経路空間 mutation・IS/混合提案・MLMC のガウス増分・ブラウン/GBM 経路、
# gaussian_copula_spearman (正規周辺/相関) や rr_neural_surrogate_study (ELM 隠れ W,b を randn)、
# Merton/credit/ruin/option のガウス経路シミュレーションが正規乱数を消費する。
# 受理・棄却 (acceptance_rejection_sampling_bridge) や Woodcock と違い、棄却なしの決定的 2D 変換。
using Test, Printf, Random

# 1 対の Box-Muller 変換。
function box_muller(u1, u2)
    r2 = -2*log(u1)
    th = 2π*u2
    return sqrt(r2)*cos(th), sqrt(r2)*sin(th)
end

@testset "Box-Muller: exact transform identity, population moments, seeded MC" begin
    # --- 決定的な変換の検算 (U1=1/2, U2=1/4 -> θ=π/2, R2=2 ln2) ---
    Z0d, Z1d = box_muller(0.5, 0.25)
    @test isapprox(Z0d, 0.0; atol=1e-12)
    @test isapprox(Z1d, sqrt(2*log(2.0)); atol=1e-12)
    @test isapprox(Z0d^2 + Z1d^2, -2*log(0.5); atol=1e-12)

    # --- 種固定 MC: 平均0・分散1・共分散0 (緩いが大 N で統計的に十分安全な閾値) ---
    rng = MersenneTwister(20261233)
    N = 300_000
    s0 = s1 = s00 = s11 = s01 = 0.0
    for _ in 1:N
        z0, z1 = box_muller(rand(rng), rand(rng))
        s0 += z0;  s1 += z1
        s00 += z0*z0; s11 += z1*z1; s01 += z0*z1
    end
    m0, m1 = s0/N, s1/N
    v0 = (s00 - s0^2/N)/(N-1)
    v1 = (s11 - s1^2/N)/(N-1)
    cv = (s01 - s0*s1/N)/(N-1)

    @test abs(m0) < 0.02 && abs(m1) < 0.02     # SE(mean)≈0.00183
    @test abs(v0 - 1) < 0.03 && abs(v1 - 1) < 0.03  # SE(var)≈0.0026
    @test abs(cv) < 0.02                        # 真の共分散 0, SE≈0.00183

    @printf("Box-Muller bridge: deterministic identity Z0^2+Z1^2=-2lnU1; MC N=%d mean=(%.4f,%.4f) var=(%.4f,%.4f) cov=%.5f (exact 0,1,0); inverse-transform Exp primitive + uniform angle -> independent normals\n",
            N, m0, m1, v0, v1, cv)
end
