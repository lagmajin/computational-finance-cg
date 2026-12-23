# L1=40, L2=5 での S² 区間伝播 (共有パスサンプラーを使用)
#
# 1 本のパスから全インデックスの Δ を得て、各インデックスの E[v²] に
# サブサンプリング区間を作り、S² へ単調伝播する。
#
#   julia --project=. experiments/subsampling_s2_large.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function diagnose(x; s)
    n = length(x)
    b = n ÷ s
    theta = mean(x)
    blocks = [mean(@view x[(k - 1) * s + 1:k * s]) for k in 1:b]
    z = sqrt(n) .* (blocks .- theta)
    q = quantile(z, (0.025, 0.975))
    lo = theta - q[2] / sqrt(n)
    hi = theta - q[1] / sqrt(n)
    return (theta = theta, lo = lo, hi = hi, contains = lo <= theta <= hi)
end

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 40
    L2 = 5
    n = 20_000
    s = 1000
    windows = (("(0.1,0.5)", 0.1, 0.5), ("(0.1,1.0)", 0.1, 1.0))

    summary = Dict{String, Tuple{Float64, Float64, Float64, Int}}()
    for (name, lo, hi) in windows
        rng = Xoshiro(4)
        samples = Array{Float64}(undef, n, L1 + 1, L2 + 1)
        t0 = time()
        for k in 1:n
            samples[k, :, :] = mimc_path_values(scene, rng, L1, L2; lo = lo,
                                                hi = hi)
        end
        sig = 0.0
        sig_lo = 0.0
        sig_hi = 0.0
        n_invalid = 0
        for l1 in 0:L1, l2 in 0:L2
            r = diagnose(samples[:, l1 + 1, l2 + 1] .^ 2; s = s)
            r.contains || (n_invalid += 1)
            C = (l1 + 1) * (1 << l2)
            sig += sqrt(max(r.theta, 0.0) * C)
            sig_lo += sqrt(max(r.lo, 0.0) * C)
            sig_hi += sqrt(max(r.hi, 0.0) * C)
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
