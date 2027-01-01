# julia --startup-file=no experiments/perspective_correct_interpolation_bridge.jl
# FE->CG 橋渡し (ラスタライズ/射影補間): スクリーン線形補間は誤りで、1/z と a/z が線形。
#
# 透視投影された三角形をラスタライズすると、ピクセルのスクリーン重心座標 λ (Σλ=1) が得られる。
# 奥行き z_i が頂点間で異なると、属性をそのまま a=Σλ_i a_i で補間してはいけない。射影補間では
#   1/z = Σ λ_i (1/z_i),   a/z = Σ λ_i (a_i/z_i),   a = (a/z)/(1/z)
# が正しい。これはビュー空間重心 β_i=(λ_i/z_i)/Σ(λ_j/z_j) による a=Σβ_i a_i, z=Σβ_i z_i と同値。
# 奥行きが揃えば (z_i が一定) 補正は Σλ_i a_i に一致する。
#
# ここでは画面座標・奥行き・属性をすべて Rational にし、重心座標を外積/面積比から実際に計算して
# 補間式と「ナイーブ線形の誤差」を exact に検証する (RNG なし)。
# 接続: area_light_triangle_sampling (重心写像)・light_measure (面積⇔立体角 Jacobian)・
#       テクスチャ/深度バッファ・ラスタライザの attribute interpolation。FE の射影/有理補間と同型。
using Test, Printf

cross2(ax, ay, bx, by) = ax*by - ay*bx

"2D barycentric weights (lA,lB,lC) of P wrt triangle A,B,C via signed-area ratios."
function bary2(A, B, C, P)
    den = cross2(B[1]-A[1], B[2]-A[2], C[1]-A[1], C[2]-A[2])
    lB = cross2(P[1]-A[1], P[2]-A[2], C[1]-A[1], C[2]-A[2]) / den
    lC = cross2(B[1]-A[1], B[2]-A[2], P[1]-A[1], P[2]-A[2]) / den
    lA = 1 - lB - lC
    return (lA, lB, lC)
end

invdepth_sum(λ, z) = sum(λ[i]/z[i] for i in 1:3)
pc_depth(λ, z) = inv(invdepth_sum(λ, z))
pc_attribute(λ, z, a) = sum(λ[i]*a[i]/z[i] for i in 1:3) / invdepth_sum(λ, z)
function view_weights(λ, z)
    s = invdepth_sum(λ, z)
    return ((λ[1]/z[1])/s, (λ[2]/z[2])/s, (λ[3]/z[3])/s)
end
naive_attribute(λ, a) = sum(λ[i]*a[i] for i in 1:3)

@testset "Perspective-correct interpolation: 1/z linearity and attribute correction" begin
    # 画面三角形 A(0,0), B(4,0), C(0,4) と点 P(1,1)。全て Rational。
    A = (0//1, 0//1); B = (4//1, 0//1); C = (0//1, 4//1); P = (1//1, 1//1)
    λ = bary2(A, B, C, P)
    @test λ == (1//2, 1//4, 1//4)

    z = (2//1, 4//1, 8//1)
    a = (0//1, 4//1, 8//1)

    # 1/z の線形和と透視補正された奥行き。
    s = invdepth_sum(λ, z)
    @test s == 11//32
    @test pc_depth(λ, z) == 32//11

    # ビュー空間重心 β は λ/z を正規化したもの。
    β = view_weights(λ, z)
    @test β == (8//11, 2//11, 1//11)
    @test β[1] + β[2] + β[3] == 1
    @test sum(β[i]*z[i] for i in 1:3) == 32//11     # z = Σβ z は 1/Σλ/z と一致

    # 属性: 透視補正 = β 補間 = (a/z の和)/(1/z の和)。
    @test pc_attribute(λ, z, a) == 16//11
    @test sum(β[i]*a[i] for i in 1:3) == 16//11

    # ナイーブな画面線形補間は異なり、この例では 3 vs 16/11 (過大評価 17/11)。
    naive = naive_attribute(λ, a)
    @test naive == 3
    @test naive != pc_attribute(λ, z, a)
    @test naive - pc_attribute(λ, z, a) == 17//11

    # 頂点上 P=B では λ=(0,1,0) となり、頂点の z,a を正確に返す。
    λB = bary2(A, B, C, B)
    @test λB == (0//1, 1//1, 0//1)
    @test pc_depth(λB, z) == 4//1
    @test pc_attribute(λB, z, a) == 4//1

    # 奥行きが全て等しければ補正は消え、透視補正 = ナイーブ線形。
    zflat = (2//1, 2//1, 2//1)
    @test pc_depth(λ, zflat) == 2//1
    @test pc_attribute(λ, zflat, a) == naive_attribute(λ, a)
    @test pc_attribute(λ, zflat, a) == 3

    @printf("Perspective interpolation bridge: lambda=(1/2,1/4,1/4), z_pc=32/11=%.4f, a_pc=16/11=%.4f vs naive=3 (error 17/11=%.4f)\n",
            32/11, 16/11, 17/11)
end
