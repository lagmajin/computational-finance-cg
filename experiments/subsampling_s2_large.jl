# L1=40, L2=5 での S² 区間伝播 (共有パスサンプラー、n = 1e6)
#
# メモリを抑えるため、ブロック平均をオンラインで蓄積する。
# 各インデックスの E[v²] にサブサンプリング区間を作り、S² へ単調伝播する。
#
#   julia --project=. experiments/subsampling_s2_large.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 40
    L2 = 5
    n = 1_000_000
    s = 10_000
    nb = n ÷ s
    windows = (("(0.1,0.5)", 0.1, 0.5), ("(0.1,1.0)", 0.1, 1.0))

    summary = Dict{String, Tuple{Float64, Float64, Float64, Int}}()
    for (name, lo, hi) in windows
        rng = Xoshiro(4)
        blocks = zeros(nb, L1 + 1, L2 + 1)
        t0 = time()
        for kb in 1:nb
            acc = zeros(L1 + 1, L2 + 1)
            for _ in 1:s
                m = mimc_path_values(scene, rng, L1, L2; lo = lo, hi = hi)
                acc .+= m .^ 2
            end
            blocks[kb, :, :] = acc ./ s
        end
        sig = 0.0
        sig_lo = 0.0
        sig_hi = 0.0
        n_invalid = 0
        for l1 in 0:L1, l2 in 0:L2
            bl = blocks[:, l1 + 1, l2 + 1]
            theta = mean(bl)
            z = sqrt(nb) .* (bl .- theta)
            q = quantile(z, (0.025, 0.975))
            lo_ci = theta - q[2] / sqrt(nb)
            hi_ci = theta - q[1] / sqrt(nb)
            lo_ci <= theta <= hi_ci || (n_invalid += 1)
            C = (l1 + 1) * (1 << l2)
            sig += sqrt(max(theta, 0.0) * C)
            sig_lo += sqrt(max(lo_ci, 0.0) * C)
            sig_hi += sqrt(max(hi_ci, 0.0) * C)
        end
        summary[name] = (sig^2, sig_lo^2, sig_hi^2, n_invalid)
        @printf("%-10s 無効インデックス数 = %3d  S² = %9.3f  区間 [%9.3f, %9.3f]  (%.0f s)\n",
                name, n_invalid, sig^2, sig_lo^2, sig_hi^2, time() - t0)
    end
    a = summary["(0.1,0.5)"]
    b = summary["(0.1,1.0)"]
    @printf("区間の重なり = %s\n", string(a[2] <= b[3] && b[2] <= a[3]))
end

main()
