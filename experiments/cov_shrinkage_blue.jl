# julia --startup-file=no experiments/cov_shrinkage_blue.jl
# ノイズのある 2x2 共分散推定を Ledoit-Wolf 型に対角へ縮小して BLUE 重みを安定化。
# 独立タイル/履歴 (difference_overlap.jl) の真の分散 a=2/(T-1), b=16/27, c=0 を使用。
using Test, Printf

# 対角ターゲット F=diag(S) への LW 縮小: delta*F + (1-delta)*S。
# 対角成分は不変、非対角 S01 は (1-delta) S01 に縮む。
shrink_offdiag(s01, delta) = (1 - delta) * s01

blue_weight(s00, s01, s11) = (s00 - s01) / (s00 + s11 - 2*s01)

risk(w, a, b, c) = (1-w)^2*a + w^2*b - 2*w*(1-w)*c

@testset "Covariance shrinkage for BLUE weights" begin
    a = 2//3          # 履歴 T=4 の分散 2V^2/(T-1), V=1
    b = 16//27        # N=8 2階差分タイルの分散 (difference_overlap.jl)
    c = 0//1          # 独立タイル/履歴

    # 縮小は δ=0 で生の共分散、δ=1 で完全対角。
    s01 = 3//10
    @test shrink_offdiag(s01, 0//1) == s01
    @test shrink_offdiag(s01, 1//1) == 0
    @test shrink_offdiag(s01, 1//2) == 3//20
    for d in (0//1, 1//4, 1//2, 3//4, 1//1)
        @test 0 <= shrink_offdiag(s01, d) <= s01
    end

    # 真の c=0 では対角ターゲットは構造的に正しく、縮小は非対角ノイズを 0 へ戻す。
    # 生の推定 S01 が ± に振れても、縮小後 |S01| は単調に減る。
    for noisy in (3//10, -2//5)
        for d1 in (0//1, 1//4, 1//2, 3//4)
            @test abs(shrink_offdiag(noisy, d1)) >= abs(shrink_offdiag(noisy, d1 + 1//4))
        end
    end

    # oracle BLUE 重みと MSE (difference_overlap.jl の 9/17, 16/51)。
    wstar = (a - c) / (a + b - 2*c)
    @test wstar == 9//17
    @test risk(wstar, a, b, c) == 16//51
    for w in (0//1, 1//3, 1//2, 2//3, 1//1)
        @test risk(wstar, a, b, c) <= risk(w, a, b, c)
    end

    # 推定共分散 (s00,s01,s11) からの重み: 縮小で S01 ノイズの重み感度が下がる。
    s00, s11 = a, b
    raw = blue_weight(s00, 3//10, s11)
    shrunk = blue_weight(s00, shrink_offdiag(3//10, 1//2), s11)
    oracle = blue_weight(s00, 0//1, s11)
    @test abs(shrunk - oracle) <= abs(raw - oracle)

    @printf("oracle w*=%s risk=%s; raw=%.4f shrunk=%.4f\n",
            string(wstar), string(risk(wstar,a,b,c)),
            Float64(raw), Float64(shrunk))
end
