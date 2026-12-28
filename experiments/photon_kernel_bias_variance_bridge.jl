# julia --startup-file=no experiments/photon_kernel_bias_variance_bridge.jl
# FE->CG 橋渡し (photon mapping / 密度推定編): カーネル gather のバイアス・分散 exact core。
#
# フォトンマッピングは光源から撃った光子をシーンに蓄積し、レンダリング時に半径 r 内の
# 光子をカーネルで gather して放射輝度/密度を推定する (caustics・体積・複雑な光輸送)。
# 半径 r はトレードオフ: 小さいと光子数不足で分散 (ノイズ) 大、大きいと平滑化バイアス
# (blur/エッジバイアス) 大。FE/統計のカーネル密度推定・Nadaraya-Watson 回帰・ローカル尤度・
# MSE=bias^2+variance・境界カーネル補正を CG の photon gather に対応させる。
#
# ここでは 1D 一様光子密度 f=1 on [0,1], N iid, box/top-hat カーネル半径 r の exact モーメント。
# 内点 x=1/2 (カーネル長 2r, 光子確率 p=2r, K~Bin(N,p)) と境界 x=0 (ドメイン外には光子なし,
# 交差長 r, K~Bin(N,r)) を Rational で検証する。
using Test, Printf

# 内点: カーネル [x-r,x+r] がドメイン内, 長さ 2r。K~Bin(N,2r), 推定 fhat=K/(2rN)。
interior_expected_K(N, r) = N*(2r)
interior_Ehat(N, r) = interior_expected_K(N, r)/(2r*N)          # E[K]/(2rN) = 1 (不偏)
interior_var(N, r) = (1-2r)/(2r*N)                              # Var(K)/(2rN)^2, p=2r

# 境界 x=0: カーネル [-r,r]∩[0,1]=[0,r], 交差長 r。K~Bin(N,r), E[K]=Nr。
boundary_expected_K(N, r) = N*r
naive_boundary_Ehat(N, r) = boundary_expected_K(N, r)/(2r*N)    # 全カーネル長 2r で正規化
corrected_boundary_Ehat(N, r) = boundary_expected_K(N, r)/(r*N) # 交差長 r で正規化 (境界補正)

@testset "Photon kernel gather: interior variance-radius and boundary bias exact" begin
    N, r = 8, 1//4

    # --- 内点 (一様密度・カーネルがドメイン内): 平滑化バイアス 0, 分散は半径で減る ---
    @test interior_Ehat(N, r) == 1
    @test interior_var(N, r) == 1//8                 # Var(K)=2, fhat=K/4 -> 2/16
    for rr in (1//4, 3//8)
        @test interior_Ehat(N, rr) == 1             # 一様・内点ではどの r でも不偏
        @test interior_var(N, rr) >= 0
    end
    # 半径↑ -> 窓内光子↑ -> 分散↓ (ノイズ減少)。r=1/2 で全光子・分散 0。
    @test interior_var(N, 1//4) > interior_var(N, 3//8)
    @test interior_var(N, 3//8) == 1//24
    @test interior_var(N, 1//2) == 0

    # --- 境界 x=0: カーネルがドメイン外にはみ出す。全長 2r 正規化だと過小推定 ---
    @test boundary_expected_K(N, r) == 2
    @test naive_boundary_Ehat(N, r) == 1//2
    @test naive_boundary_Ehat(N, r) - 1 == -1//2    # 真の密度 1 に対し -1/2 の境界バイアス
    # 交差長 r で正規化する境界カーネル補正でバイアス除去。
    @test corrected_boundary_Ehat(N, r) == 1
    @test corrected_boundary_Ehat(N, r) - 1 == 0

    @printf("Photon gather: interior r=1/4 E[fhat]=%s Var=%s (>r=3/8 Var=%s); boundary naive E=%s bias=-1/2, intersect-length correction E=%s bias 0\n",
            string(interior_Ehat(N,r)), string(interior_var(N,r)),
            string(interior_var(N,3//8)), string(naive_boundary_Ehat(N,r)),
            string(corrected_boundary_Ehat(N,r)))
end
