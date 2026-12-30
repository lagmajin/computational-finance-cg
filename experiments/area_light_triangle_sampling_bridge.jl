# julia --startup-file=no experiments/area_light_triangle_sampling_bridge.jl
# FE->CG 橋渡し (面光源/メッシュ発光サンプリング): 三角形一様面積・barycentric 逆変換 exact/MC。
#
# レイトレーサの direct lighting で面光源/メッシュ emitter 上の点を一様にサンプルする基礎。
# 三角形 A,B,C の面積 A_tri=|(B-A)x(C-A)|/2, 面積一様 pdf=1/A_tri。PBRT の面積保存写像:
#   su=sqrt(U1);  w_A=1-su, w_B=U2*su, w_C=(1-U2)*su   (w_A+w_B+w_C=1)
#   P = w_A A + w_B B + w_C C
# 一様面積サンプルなので E[w_A]=E[w_B]=E[w_C]=1/3, E[P]=(A+B+C)/3 (centroid)。
# 逆 CDF/RN 変換で、面積測度 pdf と IS 尤度比 f/pdf は NEE・light×BSDF MIS の基礎
# (glass_nee_cost / nee_convergence は NEE のコスト/収束側で、ここはその幾何サンプラ側)。
# cosine_hemisphere_is (方向/BSDF), freeflight_collision (体積距離), thin_lens_dof (カメラ円盤)
# と同じ逆変換・確率密度の骨格。QMC/stratified/antithetic で面・レンズ・光源サンプルを相関化すると
# 分散が下がる (並行 wave の qmc/pixel/rr_antithetic 系)。
# 注意: 単一三角形・拡散一様面の toy。実メッシュ光源は面積比例の多角形選択・solid angle・可視性・
# NEE と BSDF/light の MIS・テクスチャ/BRDF が要り、実トレーサ/クラウド実測は別。
using Test, Printf, Random

# 2 独立一様乱数から三角形面積一様 barycentric 座標への逆変換 (PBRT uniform-sample-triangle)。
function uniform_triangle_bary(u1, u2)
    su = sqrt(u1)
    wA = 1 - su
    wB = u2*su
    wC = (1 - u2)*su
    return wA, wB, wC
end

@testset "Area-light triangle sampling: barycentric map, centroid moments, uniform area" begin
    A = (0.0, 0.0); B = (1.0, 0.0); C = (0.0, 1.0)

    # 面積と面積 pdf。
    area = 0.5*abs((B[1]-A[1])*(C[2]-A[2]) - (B[2]-A[2])*(C[1]-A[1]))
    @test isapprox(area, 0.5; atol=1e-12)
    @test isapprox(1/area, 2.0; atol=1e-12)     # 一様面積サンプリングの pdf = 1/A

    # 決定的写像検算: U1=1/4 (sqrt=1/2), U2=1/2 -> (wA,wB,wC)=(1/2,1/4,1/4), P=(1/4,1/4)。
    wA, wB, wC = uniform_triangle_bary(0.25, 0.5)
    @test isapprox(wA, 0.5; atol=1e-12)
    @test isapprox(wB, 0.25; atol=1e-12)
    @test isapprox(wC, 0.25; atol=1e-12)
    @test isapprox(wA+wB+wC, 1.0; atol=1e-12)
    px = wA*A[1] + wB*B[1] + wC*C[1]
    py = wA*A[2] + wB*B[2] + wC*C[2]
    @test isapprox(px, 0.25; atol=1e-12)
    @test isapprox(py, 0.25; atol=1e-12)

    # 種固定 MC: 面積一様標本 -> E[P]=centroid (1/3,1/3), E[w_i]=1/3。
    rng = MersenneTwister(20261234)
    N = 300_000
    sx = sy = sA = sB = sC = 0.0
    for _ in 1:N
        w0, w1, w2 = uniform_triangle_bary(rand(rng), rand(rng))
        sx += w1          # A=(0,0), B=(1,0), C=(0,1) -> P=(wB, wC)
        sy += w2
        sA += w0; sB += w1; sC += w2
    end
    mx, my = sx/N, sy/N
    mA, mB, mC = sA/N, sB/N, sC/N

    @test abs(mx - 1/3) < 0.01 && abs(my - 1/3) < 0.01
    @test abs(mA - 1/3) < 0.01 && abs(mB - 1/3) < 0.01 && abs(mC - 1/3) < 0.01
    @test isapprox(mA+mB+mC, 1.0; atol=1e-9)

    @printf("Area-light triangle bridge: area=%.3f pdf=%.1f; bary=(1-sqrtU1, U2 sqrtU1, (1-U2)sqrtU1); MC N=%d point=(%.4f,%.4f) centroid (1/3,1/3), E[w]=(%.4f,%.4f,%.4f)\n",
            area, 1/area, N, mx, my, mA, mB, mC)
end
