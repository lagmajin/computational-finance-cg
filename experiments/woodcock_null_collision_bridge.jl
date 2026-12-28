# julia --startup-file=no experiments/woodcock_null_collision_bridge.jl
# FE->CG 橋渡し (体積自由飛行・不均一媒体編): Woodcock/delta tracking (null-collision)
# の exact thinning モーメントと種固定 MC 検証。
#
# 均一媒体の直接 Exp(σ) サンプリング (volume_freeflight / freeflight_collision_mc) と違い、
# 不均一な消滅係数 σ(x) では解析的な自由飛行距離が得にくい。Woodcock/delta tracking は
# 全領域を上回る majorant σ̄>=σ(x) で候補距離 Exp(σ̄) を進め、各候補点で
#   実衝突 accept 確率 σ(x)/σ̄,  null/仮想衝突 確率 1-σ(x)/σ̄
# として null なら同じ媒体から続行する。Poisson thinning により実衝突過程は所望の σ(x) を持つ。
# ここでは検証可能な均一 σ=1, majorant σ̄=2 の膨らませた toy で機構 (null 連発・幾何停止・
# 実距離 Exp(σ)) を exact/MC 確認する; 位置依存 σ(x)・区分 majorant が実運用の拡張。
#
# FE/統計対応: Poisson thinning/superposition (poisson_thinning_superposition),
# 棄却/メジャラント提案と補正 σ/σ̄ (defensive/mixture IS, 尤度比), 幾何的停止時刻
# (Wald/optional stopping), exponential_race/memoryless_survival_hazard の競合/無記憶。
using Test, Printf, Random

# 1 回の Woodcock/delta tracking 自由飛行: (実衝突までの総距離, null 衝突回数)。
function woodcock_sample(rng; sigma_bar, sigma)
    x = 0.0
    nulls = 0
    while true
        x += -log(rand(rng))/sigma_bar          # majorant 候補の自由飛行距離
        if rand(rng) < sigma/sigma_bar         # 実衝突 (均一 toy; 不均一では σ(x)/σ̄)
            return (x, nulls)
        end
        nulls += 1                             # null/仮想衝突: 媒体を変えず続行
    end
end

@testset "Woodcock null-collision: exact Poisson-thinning and geometric moments" begin
    sigma_bar, sigma = 2//1, 1//1
    p_accept = sigma/sigma_bar
    p_null = 1 - p_accept

    @test p_accept == 1//2
    @test p_null == 1//2
    # thinned された実/null イベント率: σ̄ p_accept=σ, σ̄ p_null=σ̄-σ。
    @test sigma_bar*p_accept == sigma
    @test sigma_bar*p_null == sigma_bar - sigma

    # 最初の実衝突までの候補数 K~Geometric(p_accept) (1-indexed): E[K]=1/p=2。
    # null 回数 K-1 の期待 (1-p)/p = 1。
    @test 1/p_accept == 2//1
    @test (1-p_accept)/p_accept == 1//1

    # 実自由飛行過程は rate σ の Poisson; 透過率 (D まで実衝突なし) = e^{-σD}。
    D = 1.0
    @test isapprox(exp(-Float64(sigma)*D), exp(-1.0); atol=1e-12)
    @test isapprox(1/Float64(sigma), 1.0; atol=1e-12)          # E[実距離]=1/σ
    @test isapprox(Float64(sigma_bar-sigma)/Float64(sigma), 1.0; atol=1e-12) # E[null]
end

@testset "Woodcock null-collision: seeded MC distance/null/transmittance convergence" begin
    rng = MersenneTwister(20261227)
    Npaths = 300_000
    sigma_bar, sigma = 2.0, 1.0
    D = 1.0
    T_exact = exp(-sigma*D)                 # e^{-1}=0.367879, P(実距離>D)

    dist = Vector{Float64}(undef, Npaths)
    nulls = Vector{Int}(undef, Npaths)
    for i in 1:Npaths
        d, k = woodcock_sample(rng; sigma_bar=sigma_bar, sigma=sigma)
        dist[i] = d
        nulls[i] = k
    end
    mean_dist = sum(dist)/Npaths
    mean_null = sum(nulls)/Npaths
    trans = count(x -> x > D, dist)/Npaths

    @test abs(mean_dist - 1.0) < 0.02       # Exp(σ=1) 平均 1 (SE≈0.0018)
    @test abs(mean_null - 1.0) < 0.02       # 幾何 null 平均 1 (SE≈0.0026)
    @test abs(trans - T_exact) < 0.01       # 透過率 e^{-1} (SE≈0.00088)
    @test all(nulls .>= 0)

    @printf("Woodcock MC: mean real dist=%.4f (exact 1/σ=1), mean nulls=%.4f (exact 1), transmittance P(X>D)=%.5f (exact e^{-1}=%.5f), N=%d, σ̄=%.1f σ=%.1f p_accept=%.2f\n",
            mean_dist, mean_null, trans, T_exact, Npaths, sigma_bar, sigma, sigma/sigma_bar)
end
