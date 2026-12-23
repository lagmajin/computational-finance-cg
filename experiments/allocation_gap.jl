# 理想配分と実測コストの差 (Issue #8 の MLMC 側)
#
# 理想 = 2ε⁻²S² (連続配分)、実測 = 最終実行 Σ M_i C_i + パイロット費用。
# 整数丸め・最小 1 標本・パイロットの影響を内訳で示す。
#
#   julia --project=. experiments/allocation_gap.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    eps = 2e-2
    pilot = 100
    @printf("%10s %10s %12s %12s %12s %10s\n", "(L1,L2)", "S", "理想", "最終",
            "パイロット", "合計/理想")
    for (L1, L2) in ((10, 3), (20, 4), (40, 5))
        rng = Xoshiro(4)
        res = mimc_run((l1, l2) -> mimc_delta(scene, rng, l1, l2), L1, L2;
                       eps = eps, pilot = pilot)
        S = sum(sqrt.(res.V .* res.C))
        ideal = 2 / eps^2 * S^2
        pilotcost = pilot * sum(res.C)
        @printf("%10s %10.3f %12.3e %12.3e %12.3e %10.2f\n",
                string((L1, L2)), S, ideal, res.cost, pilotcost,
                (res.cost + pilotcost) / ideal)
    end
end

main()
