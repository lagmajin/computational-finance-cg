# 最終形のエンドツーエンド測定
#
# 同一ターゲット比較: 半球 NEE (可視判定を開口に揃えた nee_env_glass, 境界 40,7)
# vs 開口狙い NEE + 窓 (境界 40,0)。
#
#   julia --project=. experiments/final_form.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function s2run(scene, L1, L2, n; nee_hole, nee_glass = false, lo = 0.10,
               hi = 0.50)
    rng = Xoshiro(4)
    S1 = zeros(L1 + 1, L2 + 1)
    S2 = zeros(L1 + 1, L2 + 1)
    C = [(l1 + 1) * (1 << l2) for l1 in 0:L1, l2 in 0:L2]
    for _ in 1:n
        mv = glass_mimc_path_values(scene, rng, L1, L2; lo = lo, hi = hi,
                                    nee_hole = nee_hole, nee_glass = nee_glass)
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
    gh = s2run(scene, 40, 7, n; nee_hole = false, nee_glass = true)
    final = s2run(scene, 40, 0, n; nee_hole = true)
    @printf("素朴     (半球 NEE, 上面可視, 境界 40,7): S² = %10.1f, 推定値 = %.5f\n",
            naive.S2, naive.estimate)
    @printf("半球     (開口可視,        境界 40,7): S² = %10.1f, 推定値 = %.5f\n",
            gh.S2, gh.estimate)
    @printf("最終形   (開口狙い+窓,     境界 40,0): S² = %10.3f, 推定値 = %.5f\n",
            final.S2, final.estimate)
    @printf("コスト比 (最終形/半球): %.2e\n", final.S2 / gh.S2)
end

main()
