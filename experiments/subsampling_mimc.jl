# サブサンプリング妥当性診断を MIMC の窓比較へ
#
# 各インデックスの E[v²] について、区間が点推定を含む s を特定し、
# 有効な区間同士で窓 (0.1, 0.5) と (0.1, 1.0) を比較する。
#
#   julia --project=. experiments/subsampling_mimc.jl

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
    return (lo = lo, hi = hi, contains = lo <= theta <= hi,
            frac_below = mean(blocks .< theta))
end

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    n = 100_000
    for (l1, l2) in ((0, 0), (1, 0), (3, 2))
        @printf("\nインデックス (%d, %d): E[v²]\n", l1, l2)
        results = Dict{String, Vector{Any}}()
        for (name, lo, hi) in (("(0.1,0.5)", 0.1, 0.5), ("(0.1,1.0)", 0.1, 1.0))
            rng = Xoshiro(4)
            vals = Float64[]
            for _ in 1:n
                v, _ = mimc_delta_window(scene, rng, l1, l2; lo = lo, hi = hi)
                push!(vals, v)
            end
            results[name] = [(s = s, r = diagnose(vals .^ 2; s = s))
                             for s in (100, 300, 1000, 3000)]
            for (s, r) in results[name]
                @printf("%-10s %6d [%11.4e, %11.4e]  含む: %-5s ブロック<平均: %.3f\n",
                        name, s, r.lo, r.hi, string(r.contains), r.frac_below)
            end
        end
        # 有効な区間同士の重なり
        for s in (100, 300, 1000, 3000)
            ra = results["(0.1,0.5)"][findfirst(t -> t.s == s, results["(0.1,0.5)"])].r
            rb = results["(0.1,1.0)"][findfirst(t -> t.s == s, results["(0.1,1.0)"])].r
            if ra.contains && rb.contains
                overlap = ra.lo <= rb.hi && rb.lo <= ra.hi
                @printf("  s=%5d: 両方有効, 区間の重なり = %s\n", s, string(overlap))
            else
                @printf("  s=%5d: 無効な区間あり (比較不可)\n", s)
            end
        end
    end
end

main()
