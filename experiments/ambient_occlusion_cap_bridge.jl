# julia --startup-file=no experiments/ambient_occlusion_cap_bridge.jl
# FE->CG 橋渡し (可視性/アンビエントオクルージョン + IS 分散): 法線まわりのキャップ遮蔽を exact に。
#
# シェーディング点の法線を +z、遮蔽物が極角 θ<=α の方向キャップ (法線直上を覆う) とする。
# AO = (1/π)∫_H V(ω) cosθ dω は cos 重み付き可視率。可視は θ>α (z=cosθ∈[0,c], c=cosα)。
# z=cosθ に変数変換すると AO = 2∫_0^1 V(z) z dz = 2∫_0^c z dz = c^2 (=cos^2 α)。
#
# 3 推定量の 1 標本あたり分散 (平均は全て A=c^2):
#  - cosine 重み付きサンプル z~2z on[0,1]: 推定量 X=V (Bernoulli)。Var=A(1-A)=c^2(1-c^2)。
#  - 一様半球 z~U[0,1]: 推定量 Y=2Vz。E[Y^2]=4c^3/3, Var=4c^3/3-c^4。
#  - 最適 (可視アニュラスへ cosine を制限) z~2z/c^2 on[0,c]: 推定量は定数 c^2 で分散 0 (zero-variance IS)。
# 直感: 遮蔽が高 cos 領域を覆うと被積分関数 V cosθ は grazing 側に支持され、標準 cosine 密度 (法線付近に集中)
# は不整合になる。遮蔽なし V=1 では cosine が最適 (cosine_hemisphere_is_bridge) だが、遮蔽下では
# 「可視性で変調された」密度が最適。zero_variance_is / defensive_mixture_is / mis_balance と接続。
using Test, Random, Printf

# ---- exact / closed-form moments (c = cos α) ----
ao_value(c) = c*c
var_cosine(c) = c*c*(1 - c*c)                 # Bernoulli V under cosine measure
var_uniform(c) = 4*c*c*c/3 - c*c*c*c          # Y=2 V z under uniform hemisphere

@testset "Ambient occlusion cap: exact cosine-weighted visibility and IS variances" begin
    # 境界: α=0 (c=1) 遮蔽なし A=1; α=π/2 (c=0) 半球全体遮蔽 A=0。
    @test ao_value(1.0) == 1.0
    @test var_cosine(1.0) == 0.0
    @test var_uniform(1.0) ≈ 1/3 atol=1e-12    # 4/3 - 1
    @test ao_value(0.0) == 0.0
    @test var_cosine(0.0) == 0.0
    @test var_uniform(0.0) == 0.0

    # α=π/3 (60°): c=1/2, A=1/4。
    c = 0.5
    A = ao_value(c)
    vc = var_cosine(c)
    vu = var_uniform(c)
    @test cos(π/3) ≈ 0.5 atol=1e-12
    @test cos(π/3)^2 ≈ A atol=1e-12
    @test A ≈ 1/4 atol=1e-12
    @test vc ≈ 3/16 atol=1e-12
    @test vu ≈ 5/48 atol=1e-12
    # この遮蔽形状では一様半球の方が標準 cosine より分散が小さい (遮蔽で最適密度が変わる)。
    @test vu < vc

    # ---- fixed-seed MC で平均・分散を確認 (方位角対称なので z=cosθ のみサンプル) ----
    rng = MersenneTwister(20270101)
    N = 300_000
    sc = 0.0; sc2 = 0.0; su = 0.0; su2 = 0.0
    for _ in 1:N
        zc = sqrt(rand(rng))          # cosine-weighted: z density 2z
        Vc = zc < c ? 1.0 : 0.0       # cap z>=c blocked; visible z<c
        x = Vc
        sc += x; sc2 += x*x

        zu = rand(rng)                # uniform hemisphere: z uniform [0,1]
        Vu = zu < c ? 1.0 : 0.0
        y = 2*Vu*zu
        su += y; su2 += y*y
    end
    mc_c_mean = sc/N; mc_c_var = sc2/N - mc_c_mean^2
    mc_u_mean = su/N; mc_u_var = su2/N - mc_u_mean^2

    @test mc_c_mean ≈ A atol=0.01
    @test mc_c_var  ≈ vc rtol=0.12
    @test mc_u_mean ≈ A atol=0.01
    @test mc_u_var  ≈ vu rtol=0.15
    @test mc_u_var < mc_c_var         # 1.8x 差で N=300k なので頑健

    # ---- 最適 IS: 可視アニュラスに cosine を制限 z=c√U、推定量は定数 c^2 ----
    rng2 = MersenneTwister(777)
    sz = 0.0; sz2 = 0.0; zmax = 0.0
    for _ in 1:N
        z = c*sqrt(rand(rng2))                 # density 2z/c^2 on [0,c]
        zmax = max(zmax, z)
        fstar = 2*z/(c*c)                      # 正規化済み条件付き密度
        est = iszero(z) ? c*c : (2*z)/fstar    # AO z-被積分 2Vz / f* = c^2
        sz += est; sz2 += est*est
    end
    opt_mean = sz/N; opt_var = sz2/N - opt_mean^2
    @test 0.0 <= zmax < c
    @test opt_mean ≈ A atol=1e-10
    @test opt_var ≈ 0.0 atol=1e-18

    @printf("AO cap alpha=60deg: A=%.4f | cosine var exact=%.5f mc=%.5f | uniform var exact=%.5f mc=%.5f | optimal var=0\n",
            A, vc, mc_c_var, vu, mc_u_var)
end
