# julia --startup-file=no experiments/gaussian_copula_spearman.jl
# 金融のガウス・コピュラ依存: 2 変量正規の Pearson 相関 rho と母集団
# Spearman 順位相関 rho_S の関係 rho_S = (6/pi) asin(rho/2)。
# 有限順列の Spearman 式 (spearman_rank_copula.jl) の母集団・コピュラ版。
using Test, Printf

gaussian_copula_spearman(rho) = 6/pi * asin(rho/2)

@testset "Gaussian copula Pearson-Spearman relation" begin
    # 端点は線形相関と順位相関が一致: 完全単調/反対単調/無相関。
    @test isapprox(gaussian_copula_spearman(1.0), 1.0; atol=1e-12)
    @test isapprox(gaussian_copula_spearman(-1.0), -1.0; atol=1e-12)
    @test gaussian_copula_spearman(0.0) == 0.0

    # ガウス・コピュラでは順位相関は |rho| よりわずかに小さい。
    for r in (-0.5, 0.25, 0.5)
        rs = gaussian_copula_spearman(r)
        @test abs(rs) <= abs(r) + 1e-12
        @test sign(rs) == sign(r)
    end
    @test isapprox(gaussian_copula_spearman(0.25), 0.2394; atol=5e-4)
    @test isapprox(gaussian_copula_spearman(0.5), 0.4826; atol=5e-4)
    @test isapprox(gaussian_copula_spearman(-0.5), -0.4826; atol=5e-4)

    # asin の非線形性: |rho| が大きいほど Pearson-Spearman の差は広がる。
    gap(r) = abs(r) - abs(gaussian_copula_spearman(r))
    @test gap(0.5) > gap(0.25)

    @printf("rho=0.25 -> rho_S=%.4f; rho=0.5 -> %.4f; endpoints +/-1,0 exact\n",
            gaussian_copula_spearman(0.25), gaussian_copula_spearman(0.5))
end
