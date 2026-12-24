# julia --startup-file=no experiments/jensen_inverse_convexity.jl
# 金融の convexity adjustment (凸性補正) を、逆数プラグイン推定の Jensen バイアスとして検算。
# X>0, f(x)=1/x は凸 (f''=2/x^3>0)。Jensen: E[1/X] >= 1/E[X]。
# 対称 2 点 X=1±eps (等確率) で E[X]=1, E[1/X]=1/(1-eps^2), gap=eps^2/(1-eps^2)。
using Test, Printf

einverse_symmetric(eps) = (1/(1-eps) + 1/(1+eps)) / 2
jensen_gap(eps) = einverse_symmetric(eps) - 1   # E[X]=1 なので 1/E[X]=1

@testset "Jensen convexity bias of inverse estimates" begin
    # ノード MC 例: X in {1/2, 3/2} 等確率。
    eps = 1//2
    @test einverse_symmetric(eps) == 4//3
    @test jensen_gap(eps) == 1//3
    @test einverse_symmetric(eps) >= 1   # E[1/X] >= 1/E[X]

    # 小さい eps: 厳密 gap = eps^2/(1-eps^2), 2 次近似 eps^2 に収束 (上側)。
    for (e, exact_gap) in ((1//10, 1//99), (1//100, 1//9999))
        @test einverse_symmetric(e) == 1/(1-e^2)
        @test jensen_gap(e) == exact_gap
        @test jensen_gap(e) >= e^2                 # 2 次近似 eps^2 を下回らない
        @test isapprox(Float64(jensen_gap(e)), Float64(e^2); rtol=2e-2)
    end

    # Jensen の一般形: 任意の正の 2 点で E[1/X] >= 1/E[X]。
    for (x1, x2, pr) in ((1//2, 3//2, 1//2), (1//4, 1, 3//4), (2, 4, 1//3))
        EX = pr*x1 + (1-pr)*x2
        Einv = pr*(1/x1) + (1-pr)*(1/x2)
        @test Einv >= 1/EX
    end

    @printf("eps=1/2: E[1/X]=%s gap=%s; inverse plug-in is upward biased\n",
            string(einverse_symmetric(1//2)), string(jensen_gap(1//2)))
end
