# julia --startup-file=no experiments/fisher_z_correlation_ci.jl
# 相関係数 rho の Fisher z 変換信頼区間 (金融の相関/分散化リスクの標準ツール)。
# repo の対偶・ゲート・履歴相関 rho の小標本不安定さ (符号揺れ, n=500k で消える) に対し、
# ガウス前提の基準 CI を与える。重い裾/有界スパイクでは subsampling CI が頑健側。
using Test, Printf

fisher_z(r) = atanh(r)
fisher_se(n) = 1/sqrt(n-3)
fisher_ci(r, n; zcrit=1.959963984540054) =
    let z = fisher_z(r), h = zcrit*fisher_se(n)
        (tanh(z-h), tanh(z+h))
    end

@testset "Fisher z correlation transform and CI" begin
    # 変換の恒等性と原点。
    @test fisher_z(0) == 0
    @test tanh(fisher_z(0.25)) ≈ 0.25 atol=1e-12
    for r in (-0.5, 0.0, 0.25, 0.8)
        @test tanh(fisher_z(r)) ≈ r atol=1e-12
    end

    # rho=0.25, n=50: z=atanh(0.25)~0.2554, SE=1/sqrt(47)~0.1459。
    z = fisher_z(0.25)
    @test isapprox(z, 0.2554; atol=5e-4)
    @test isapprox(fisher_se(50), 0.1459; atol=5e-4)
    lo, hi = fisher_ci(0.25, 50)
    # 95% CI はおよそ [-0.031, 0.494] で 0 を含む (弱い相関・小標本)。
    @test isapprox(lo, -0.0305; atol=2e-3)
    @test isapprox(hi, 0.4940; atol=2e-3)
    @test lo < 0.25 < hi

    # n が増えると区間は狭くなる。
    lo500, hi500 = fisher_ci(0.25, 500)
    @test (hi500-lo500) < (hi-lo)

    @printf("rho=0.25 n=50 Fisher 95%% CI=[%.4f, %.4f] (includes 0)\n", lo, hi)
end
