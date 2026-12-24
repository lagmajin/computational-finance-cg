# julia --startup-file=no experiments/ce_mixture_update.jl
# クロスエントロピー/適応的重要度サンプリングの 2 出口 toy exact core。
# 出口 H/C の事前確率 pH,pC、寄与 fH,fC、IS 混合 q: H を alpha, C を 1-alpha。
# 決定論的 2 出口では最適混合 alpha* = a/(a+b), a=pH*fH, b=pC*fC で
# 両出口の IS 重みが a+b (= 平均 mu) にそろい分散 0 (ゼロ分散 IS)。
using Test, Printf

is_mean(al, a, b) = al*(a/al) + (1-al)*(b/(1-al))
is_var(al, a, b) = a^2/al + b^2/(1-al) - (a+b)^2

# バッチの CE/重み付き最尤更新: H サンプルの IS 寄与質量 / 全寄与質量。
# 現在の混合 alpha0 で N 本描くと E[nH * a/alpha0] = N a, E[nC * b/(1-alpha0)] = N b。
ce_target(a, b) = a / (a + b)

@testset "Cross-entropy adaptive mixture (2-exit exact)" begin
    pH, fH = 1//100, 90      # 開口 direct
    pC, fC = 1//10000, 1000  # コースティクス
    a = pH*fH                # 9/10
    b = pC*fC                # 1/10
    mu = a + b               # 1
    @test a == 9//10
    @test b == 1//10
    @test mu == 1

    alpha_star = ce_target(a, b)
    @test alpha_star == 9//10

    # 不偏性: 平均は全 alpha で mu。台集合が両出口を覆う (0<alpha<1) ことが条件。
    for al in (1//2, 9//10, 99//100)
        @test is_mean(al, a, b) == mu
    end

    # 分散: alpha* で 0、片寄ると増える。
    @test is_var(alpha_star, a, b) == 0
    @test is_var(1//2, a, b) == 16//25
    @test is_var(99//100, a, b) == 9//11
    @test is_var(1//2, a, b) > is_var(alpha_star, a, b)
    @test is_var(99//100, a, b) > is_var(alpha_star, a, b)

    # 最適混合では両出口の実現 IS 推定量が mu に等しい。
    @test a/alpha_star == mu
    @test b/(1-alpha_star) == mu

    # CE 更新の期待値は最適混合に一致 (有限バッチ比の期待値ではなく質量の期待値)。
    N = 200000
    alpha0 = 1//2
    @test N*a / (N*(a+b)) == alpha_star
    @test ce_target(a, b) == alpha_star

    @printf("a=%s b=%s mu=%s alpha*=%s var(0.5)=%.4f var(alpha*)=%g\n",
            string(a), string(b), string(mu), string(alpha_star),
            Float64(is_var(1//2, a, b)), Float64(is_var(alpha_star, a, b)))
end
