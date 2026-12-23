using Test
using ComputationalFinanceCG

@testset "MLMC 1D トイ問題" begin
    est, variances = mlmc_estimate(L = 8, samples = 20_000)

    # 中点近似の極限 4/3 に収束する
    @test isapprox(est, EXACT_I; atol = 1e-2)

    # カップリングにより差分の分散はレベルとともに減少する
    @test variances[end] < variances[2]

    # 分散が小さいレベルほど最適サンプル数は少なくてよい
    m = mlmc_optimal_samples(variances, 2.0 .^ (0:8); ϵ = 1e-2)
    @test m[end] < m[2]
end
