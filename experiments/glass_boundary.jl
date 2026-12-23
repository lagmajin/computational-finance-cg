# ガラス球シーンでの (L1, L2) 境界の区間付き測定
#
# 尾 T = P_{L1max,L2max} - P_{l1,l2} を共有パスで評価し、
# サブサンプリング区間の |尾| ≤ ε/2 判定で最小境界を探す。
#
#   julia --project=. experiments/glass_boundary.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = GlassScene()
    L1 = 40
    L2 = 4
    n = 100_000
    s = 5_000
    eps = 2e-2
    rng = Xoshiro(4)
    boundaries = ((40, 0), (40, 1), (40, 2), (40, 3), (40, 4))
    tails = zeros(n, length(boundaries))
    t0 = time()
    for k in 1:n
        mv = glass_mimc_path_values(scene, rng, L1, L2; lo = 0.10, hi = 0.50, nee_hole = true)
        pf = sum(mv)
        for (bi, (b1, b2)) in enumerate(boundaries)
            tails[k, bi] = pf - sum(mv[1:b1 + 1, 1:b2 + 1])
        end
    end
    @printf("サンプリング時間: %.0f s\n", time() - t0)

    @printf("尾の平均のサブサンプリング区間 (n=%d, s=%d, ε/2=%.0e):\n", n, s, eps / 2)
    @printf("%10s %12s %12s %12s %8s\n", "境界", "尾の平均", "下限", "上限", "打ち切り可")
    b = n ÷ s
    for (bi, (b1, b2)) in enumerate(boundaries)
        t = tails[:, bi]
        theta = mean(t)
        blocks = [mean(@view t[(k - 1) * s + 1:k * s]) for k in 1:b]
        z = sqrt(n) .* (blocks .- theta)
        q = quantile(z, (0.025, 0.975))
        lo = theta - q[2] / sqrt(n)
        hi = theta - q[1] / sqrt(n)
        @printf("(%3d,%2d) %12.3e %12.3e %12.3e %8s\n", b1, b2, theta, lo, hi,
                string(lo >= -eps / 2 && hi <= eps / 2 && lo <= theta <= hi))
    end
end

main()
