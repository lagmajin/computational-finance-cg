# julia --startup-file=no experiments/phong_lobe_sampling_bridge.jl
# FE->CG 橋渡し (光沢/Phong ローブの重要度サンプリング): cosine-power 半球分布の正規化・逆 CDF・モーメント exact。
#
# 鏡面反射ローブ (Phong 風) を法線まわりの軸対称ローブとして `p_n(θ)=(n+1)/(2π) cos^n θ` (θ∈[0,π/2])。
# 正規化: ∫_H cos^n θ dω = 2π∫_0^{π/2} cos^n θ sinθ dθ = 2π/(n+1)。
# u=cosθ の周辺密度は (n+1)u^n (u∈[0,1])、CDF=u^{n+1}、逆 CDF サンプル `u=U^{1/(n+1)}`, φ=2πU2。
# モーメント `E[u^k]=(n+1)/(n+k+1)`, `Var(u)=(n+1)/((n+3)(n+2)^2)`。
# n=1 は cosine 重み付き拡散 (`cosθ/π`, cosine_hemisphere_is_bridge) と一致。n→∞ で θ=0 (鏡面) に集中。
# 注意: これはローブを「方向サンプリング分布」として正規化したもの。完全な Phong/マイクロファセット BRDF の
# エネルギー保存は cosθ_i 因子と視点依存の反射軸・半球クリップを含み別物 (GGX 等は大規模コア)。
using Test, Random, Printf

lobe_Eu(n::Int, k::Int=1) = (n+1)//(n+k+1)                 # E[cos^k θ] exact Rational
lobe_varu(n::Int) = (n+1)//((n+3)*(n+2)^2)                 # Var(cosθ) exact Rational
sample_u(rng, n::Int) = rand(rng)^(1/(n+1))                # 逆 CDF

@testset "Cosine-power (Phong-like) lobe: normalization, inverse CDF, moments, concentration" begin
    # 正規化: E[u^0]=1。
    for n in (1, 2, 4, 8)
        @test lobe_Eu(n, 0) == 1
    end

    # n=1 = cosine-weighted diffuse: E[u]=2/3, E[u^2]=1/2, Var=1/18。
    @test lobe_Eu(1, 1) == 2//3
    @test lobe_Eu(1, 2) == 1//2
    @test lobe_varu(1) == 1//18

    # n=4 (Phong shininess): E[u]=5/6, E[u^2]=5/7, Var=5/252。
    @test lobe_Eu(4, 1) == 5//6
    @test lobe_Eu(4, 2) == 5//7
    @test lobe_varu(4) == 5//252
    @test lobe_Eu(4,2) - lobe_Eu(4,1)^2 == 5//252

    # 逆 CDF の往復 (u^(n+1)=U) と端点。
    for U in (0.0, 0.1, 0.5, 0.9, 1.0), n in (1, 4, 8)
        u = U^(1/(n+1))
        @test u^(n+1) ≈ U atol=1e-12
    end
    # n=1 の写像は cosine 半球の cosθ=√U と同じ。
    @test (0.25)^(1/2) ≈ sqrt(0.25)

    # シャープネス n 増で分散単調減少 (鏡面極限へ集中)。
    @test lobe_varu(8) < lobe_varu(4) < lobe_varu(1)

    # 固定 seed MC でモーメント確認 (n=1 拡散, n=8 光沢)。
    N = 300_000
    for n in (1, 8)
        rng = MersenneTwister(1000 + n)
        s1 = 0.0; s2 = 0.0
        for _ in 1:N
            u = sample_u(rng, n)
            s1 += u; s2 += u*u
        end
        m = s1/N; v = s2/N - m*m
        @test m ≈ Float64(lobe_Eu(n,1)) atol=0.005
        @test v ≈ Float64(lobe_varu(n)) rtol=0.12
        @printf("Phong lobe n=%d: E[cos]=%.5f (exact %.5f), Var=%.6f (exact %.6f)\n",
                n, m, Float64(lobe_Eu(n,1)), v, Float64(lobe_varu(n)))
    end
end
