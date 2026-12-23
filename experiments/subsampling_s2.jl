# サブサンプリング妥当性診断を MLMC コスト代理 S² へ
#
# 各レベルの E[v_l²] のサブサンプリング区間を S² = (Σ_l √(E[v_l²]·C_l))² に
# 単調伝播させる (下限は各区間の下限、上限は上限から)。
# 区間が点推定を含む (有効な) s で窓 (0.1, 0.5) と (0.1, 1.0) を比較する。
#
#   julia --project=. experiments/subsampling_s2.jl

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
    return (theta = theta, lo = lo, hi = hi, contains = lo <= theta <= hi,
            frac_below = mean(blocks .< theta))
end

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 10
    L2 = 3
    n = 20_000
    windows = (("(0.1,0.5)", 0.1, 0.5), ("(0.1,1.0)", 0.1, 1.0))

    data = Dict{String, Vector{Vector{Float64}}}()
    for (name, lo, hi) in windows
        rng = Xoshiro(4)
        data[name] = [Float64[(mimc_delta_window(scene, rng, l, L2; lo = lo,
                                                hi = hi)[1]) for _ in 1:n]
                      for l in 0:L1]
    end

    for s in (100, 300, 1000)
        @printf("s = %d\n", s)
        summary = Dict{String, Tuple{Float64, Float64, Float64, Int}}()
        for (name, _, _) in windows
            sig = 0.0
            sig_lo = 0.0
            sig_hi = 0.0
            n_invalid = 0
            for l in 0:L1
                r = diagnose(data[name][l + 1] .^ 2; s = s)
                r.contains || (n_invalid += 1)
                C = l + 1
                sig += sqrt(max(r.theta, 0.0) * C)
                sig_lo += sqrt(max(r.lo, 0.0) * C)
                sig_hi += sqrt(max(r.hi, 0.0) * C)
            end
            summary[name] = (sig^2, sig_lo^2, sig_hi^2, n_invalid)
            @printf("  %-10s 無効レベル数 = %2d  S² = %8.3f  区間 [%8.3f, %8.3f]\n",
                    name, n_invalid, sig^2, sig_lo^2, sig_hi^2)
        end
        a = summary["(0.1,0.5)"]
        b = summary["(0.1,1.0)"]
        if a[4] == 0 && b[4] == 0
            @printf("  → 両方有効。区間の重なり = %s\n",
                    string(a[2] <= b[3] && b[2] <= a[3]))
        else
            @printf("  → 無効な区間があり比較不可\n")
        end
    end
end

main()
