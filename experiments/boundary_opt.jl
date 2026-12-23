# (L1, L2) 境界の区間付き最適化
#
# 各パスで全インデックスの寄与が得られることを使い、境界を超えた尾
#   T(境界) = Σ_{i≰(l1,l2)} Δ_i
# を同一パス上で評価する。尾の平均のサブサンプリング区間の上限が ε/2 以下なら
# その境界で打ち切ってよい。
#
#   julia --project=. experiments/boundary_opt.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 40
    L2 = 8
    n = 50_000
    s = 500
    eps = 2e-2
    rng = Xoshiro(4)
    boundaries = ((40, 0), (40, 2), (40, 4), (40, 5), (40, 6), (40, 7), (40, 8))
    tails = zeros(n, length(boundaries))
    for k in 1:n
        mv = mimc_path_values(scene, rng, L1, L2; lo = 0.10, hi = 0.50)
        pf = sum(mv)
        for (bi, (b1, b2)) in enumerate(boundaries)
            tails[k, bi] = pf - sum(mv[1:b1 + 1, 1:b2 + 1])
        end
    end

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
