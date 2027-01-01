# julia --startup-file=no experiments/halton_radical_inverse_bridge.jl
# FE->CG 橋渡し (QMC 低差異列): Halton/radical-inverse の exact 桁反転と基数冪での置換・グリッド積分。
#
# Halton 列は基数 b の radical inverse φ_b(n)=Σ d_i b^{-(i+1)} (d_i は n の下位からの b 進桁)。
# 2 次元では互いに素な基数 (2,3) を使う。レンダリングのピクセル/光源/カメラ次元の QMC サンプル生成に
# 使われ、Sobol/Koksma/MLQMC (qmc_discrepancy_koksma, sobol_bridge, mlqmc_bridge_core) と同じ低差異ファミリ。
#
# ここでは浮動小数点/MC を使わず Rational exact で構造を検証する:
#  - φ_2, φ_3 の最初の値 (桁反転)。
#  - 基数冪 N=b^m では、n=0..N-1 の φ_b(n) は m 桁の桁反転が全 b^m 数の置換なので
#    {k/N : k=0..N-1} と一致する (完全な層化/ビット反転置換)。
#  - したがって N=2^m の van der Corput 平均は左リーマン・グリッド平均と一致し、
#    f(x)=x^2 の平均は (1/N)Σ(k/N)^2 = (N-1)(2N-1)/(6N^2) (真値 1/3 に O(1/N) で近づく)。
# 注意: 高次元では小さい基数間の相関が出るため Halton は scramble/ジッタが要る (Sobol が主流)。
using Test, Printf

"Radical inverse of n in base b as an exact Rational."
function radical_inverse(n::Integer, b::Integer)
    res = 0//1
    place = 1//b
    m = n
    while m > 0
        m, digit = divrem(m, b)
        res += digit*place
        place *= 1//b
    end
    return res
end

halton2(n) = (radical_inverse(n, 2), radical_inverse(n, 3))

@testset "Halton radical inverse: exact digits, base-power permutation, grid quadrature" begin
    @test radical_inverse(0, 2) == 0
    @test radical_inverse(0, 3) == 0

    # 基数 2 (van der Corput) の最初の 8 個。
    @test [radical_inverse(n,2) for n in 1:8] ==
          [1//2, 1//4, 3//4, 1//8, 5//8, 3//8, 7//8, 1//16]
    # 基数 3 の最初の 8 個。
    @test [radical_inverse(n,3) for n in 1:8] ==
          [1//3, 2//3, 1//9, 4//9, 7//9, 2//9, 5//9, 8//9]

    # 2D Halton (2,3) の最初の点。
    @test halton2(1) == (1//2, 1//3)
    @test halton2(2) == (1//4, 2//3)
    @test halton2(3) == (3//4, 1//9)

    # 基数冪 N=b^m では {φ_b(n): n=0..N-1} = {k/N} (桁反転は全桁数の置換)。
    for (b, Ns) in ((2, (2,4,8,16)), (3, (3,9)))
        for N in Ns
            pts = [radical_inverse(n, b) for n in 0:(N-1)]
            @test sort(pts) == [k//N for k in 0:(N-1)]
        end
    end

    # N=2^m の x^2 平均はグリッド和の exact 式 (N-1)(2N-1)/(6N^2)。
    for N in (2, 4, 8, 16)
        pts = [radical_inverse(n, 2) for n in 0:(N-1)]
        mean_sq = sum(x -> x*x, pts)/N
        @test mean_sq == (N-1)*(2N-1)//(6*N*N)
    end
    # 左グリッド平均は N 増で単調増加し 1/3 に近づく (N=16 で 155/512≈0.3027)。
    m2  = (1*3)//(6*4)
    m4  = (3*7)//(6*16)
    m8  = (7*15)//(6*64)
    m16 = (15*31)//(6*256)
    @test m2 == 1//8
    @test m4 == 7//32
    @test m8 == 35//128
    @test m16 == 155//512
    @test m2 < m4 < m8 < m16 < 1//3

    @printf("Halton bridge: phi2(1..4)=%s; N=16 grid mean x^2=%s (->1/3); base-power digit reversal is a permutation\n",
            string([radical_inverse(n,2) for n in 1:4]), string(m16))
end
