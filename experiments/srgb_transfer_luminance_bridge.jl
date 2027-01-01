# julia --startup-file=no experiments/srgb_transfer_luminance_bridge.jl
# FE->CG 橋渡し (カラーパイプライン + Jensen バイアス): sRGB 伝達関数・線形輝度・ガンマ平均化バイアス。
#
# 物理/MC の光は線形空間で加算・平均され、最後に 1 回だけ sRGB へ符号化される。符号化値 (ガンマ) を
# 平均してから線形化すると非線形変換のためバイアスが出る (E[g(X)] != g(E[X]), Jensen)。
#   decode (sRGB->linear): c<=0.04045 で c/12.92、それ以外は ((c+0.055)/1.055)^2.4。
#   encode (linear->sRGB): l<=0.0031308 で 12.92l、それ以外は 1.055 l^(1/2.4)-0.055。
#   輝度 (Rec.709, 線形値): Y=0.2126R+0.7152G+0.0722B。
# 接続: MC レンダリングのサンプル平均 (線形 radiance)・tone mapping/ディスプレイ・
#       非線形変換後の期待値バイアス (Jensen/凸性)。FE の確率変数の変換と期待値の順序と同型。
using Test, Printf

srgb_decode(c) = c <= 0.04045 ? c/12.92 : ((c + 0.055)/1.055)^2.4
srgb_encode(l) = l <= 0.0031308 ? 12.92*l : 1.055*l^(1/2.4) - 0.055
luminance(r, g, b) = 0.2126*r + 0.7152*g + 0.0722*b

@testset "sRGB transfer, linear Rec.709 luminance, gamma-averaging bias" begin
    # 端点と既知アンカー。
    @test srgb_decode(0.0) == 0.0
    @test srgb_decode(1.0) == 1.0
    @test srgb_encode(0.0) == 0.0
    @test srgb_encode(1.0) ≈ 1.0 atol=1e-12
    @test srgb_decode(0.5) ≈ 0.214041 atol=1e-4
    @test srgb_encode(0.5) ≈ 0.735357 atol=1e-4

    # 2 つの分岐は境界で連続 (定数は丸められているので ~1e-4 で整合)。
    c0 = 0.04045
    lin_linear_branch = c0/12.92
    lin_power_branch = ((c0 + 0.055)/1.055)^2.4
    @test lin_linear_branch ≈ 0.0031308 atol=1e-6
    @test lin_power_branch ≈ lin_linear_branch atol=1e-4

    # 往復 (encode->decode) は広いグリッドで元に戻る。
    for x in (0.0, 0.001, 0.003, 0.0031308, 0.01, 0.1, 0.214, 0.5, 0.9, 1.0)
        @test srgb_decode(srgb_encode(x)) ≈ x atol=1e-7
    end
    # decode->encode も分岐をまたいで概ね往復 (境界の丸めを除く)。
    for c in (0.0, 0.01, 0.04, 0.1, 0.5, 0.9, 1.0)
        @test srgb_encode(srgb_decode(c)) ≈ c atol=1e-6
    end

    # 輝度: 重み和=1、白=1、中間グレーは線形化後に輝度計算 (0.5 のまま重み付けしてはいけない)。
    @test 0.2126 + 0.7152 + 0.0722 ≈ 1.0 atol=1e-12
    @test luminance(1,1,1) ≈ 1.0 atol=1e-12
    gray_lin = srgb_decode(0.5)
    Y = luminance(gray_lin, gray_lin, gray_lin)
    @test Y ≈ gray_lin atol=1e-12
    @test Y ≈ 0.214041 atol=1e-4
    @test abs(Y - 0.5) > 0.28

    # ガンマ平均化バイアス: 線形 0.2 と 0.8 の正しい平均は 0.5。
    # 符号化してから平均し、再び線形化すると Jensen (encode は凹) により 0.5 を下回る。
    l1, l2 = 0.2, 0.8
    correct = (l1 + l2)/2
    gamma_naive = srgb_decode((srgb_encode(l1) + srgb_encode(l2))/2)
    @test correct == 0.5
    @test gamma_naive < correct
    @test abs(gamma_naive - correct) > 0.03

    @printf("sRGB bridge: decode(0.5)=%.5f, encode(0.5)=%.5f, Y(mid gray)=%.5f; gamma-average of 0.2/0.8 -> %.5f vs linear 0.5 (bias %.5f)\n",
            srgb_decode(0.5), srgb_encode(0.5), Y, gamma_naive, gamma_naive-0.5)
end
