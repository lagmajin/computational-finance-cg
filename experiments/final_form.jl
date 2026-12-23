# 最終形のエンドツーエンド測定
#
# 等精度の比較: 素朴 (半球 NEE, 境界 40,7) vs 最終形 (開口 NEE + 窓, 境界 40,0)。
#
#   julia --project=. experiments/final_form.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function s2run(scene, L1, L2, n; nee_hole, lo = 0.10, hi = 0.50)
    rng = Xoshiro(4)
    S1 = zeros(L1 + 1, L2 + 1)
    S2 = zeros(L1 + 1, L2 + 1)
    C = [(l1 + 1) * (1 << l2) for l1 in 0:L1, l2 in 0:L2]
    for _ in 1:n
        mv = glass_mimc_path_values(scene, rng, L1, L2; lo = lo, hi = hi,
                                    nee_hole = nee_hole)
        S1 .+= mv
        S2 .+= mv .^ 2
    end
    V = max.((S2 ./ n .- (S1 ./ n) .^ 2) .* n ./ (n - 1), 0.0)
    sig = sum(sqrt.(V .* C))
    return (S2 = sig^2, estimate = sum(S1) / n)
end

function main()
    scene = GlassScene()
    n = 100_000
    naive = s2run(scene, 40, 7, n; nee_hole = false)
    final = s2run(scene, 40, 0, n; nee_hole = true)
    @printf("素朴   (境界 40,7): S² = %10.1f, 推定値 = %.5f\n", naive.S2,
            naive.estimate)
    @printf("最終形 (境界 40,0): S² = %10.3f, 推定値 = %.5f\n", final.S2,
            final.estimate)
    @printf("コスト比 (最終形/素朴) = %.2e\n", final.S2 / naive.S2)
end

main()
