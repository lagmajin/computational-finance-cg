# 低食い違い列 (Kronecker) とブラウン橋構成の組み合わせ (厳密)
#
# ランダムウォークの線形汎関数 g = Σ_k W_k = Σ_j a_j z_j について、
# N 点の平均推定の RMS 誤差を
#   一様 MC        : σ/√N
#   Kronecker 標準 : u_j = frac(i·α_j), α_j = j·φ mod 1 (黄金比格子)
#   Kronecker 橋   : Haar 基底の粗いスケールから次元を使う
# で比較する。Kronecker 列は無理数回転で、ずれは O(1/N)。
#
#   julia --startup-file=no experiments/sobol_bridge.jl

using Printf
using Statistics
using Random

const PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]

kronecker(i::Int, j::Int) = (i * (j * 0.6180339887498949)) % 1.0

# 正規化 Haar 係数 (bridge_dimension.jl と同じ順序)
function haar_coefs(v::Vector{Float64})
    n = length(v)
    coefs = Float64[]
    push!(coefs, sum(v) / sqrt(n))
    lev = n
    while lev > 1
        half = lev ÷ 2
        for start in 0:(n ÷ lev - 1)
            idx = (start * lev + 1):(start * lev + half)
            idx2 = (start * lev + half + 1):(start * lev + lev)
            push!(coefs, (sum(v[idx]) - sum(v[idx2])) / sqrt(lev))
        end
        lev = half
    end
    return coefs
end

function main()
    n = 16
    a = [sqrt(3.0) * (n - j + 1) / sqrt(n) for j in 1:n]
    c = haar_coefs(a)
    sig = sqrt(sum(a .^ 2) / 3)

    @printf("%5s %12s %14s %14s\n", "N", "一様 MC", "Kron 標準", "Kron 橋")
    rng = Xoshiro(1)
    M = 50
    for k in 4:12
        N = 1 << k
        mc = sig / sqrt(N)
        # ランダム回転 (Cranley-Patterson) による平均推定の RMS 誤差
        err_std = 0.0
        err_br = 0.0
        for _ in 1:M
            dlt = rand(rng, n)
            tot_std = 0.0
            tot_br = 0.0
            for i in 1:N
                tot_std += sum(a[j] * (2 * mod(kronecker(i, j) + dlt[j], 1.0) - 1)
                               for j in 1:n)
                tot_br += sum(c[j] * (2 * mod(kronecker(i, j) + dlt[j], 1.0) - 1)
                              for j in 1:n)
            end
            err_std += (tot_std / N)^2
            err_br += (tot_br / N)^2
        end
        @printf("%5d %12.4e %14.4e %14.4e\n", N, mc, sqrt(err_std / M),
                sqrt(err_br / M))
    end
end

main()
