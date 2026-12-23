# ブラウン橋構成による実効次元削減 (厳密計算)
#
# ランダムウォーク W_k = Σ_{j≤k} z_j/√n (z は ±1) の線形汎関数
#   g = Σ_k W_k = v'z,  v_j = (n - j + 1)/√n
# について、各次元が説明する分散の累積を
#   標準 (増分を時間順に)  vs  ブラウン橋 (Haar 基底を粗いスケールから)
# で比較する。
#
#   julia --startup-file=no experiments/bridge_dimension.jl

using Printf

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
    v = [(n - j + 1) / sqrt(n) for j in 1:n]
    cum_std = cumsum(v .^ 2) ./ sum(v .^ 2)
    coefs = haar_coefs(v)
    cum_br = cumsum(coefs .^ 2) ./ sum(coefs .^ 2)
    @printf("g = Σ W_k (n = %d) の分散説明率の累積:\n%4s %12s %12s\n", n, "k", "標準",
            "ブラウン橋")
    for k in 1:8
        @printf("%4d %12.4f %12.4f\n", k, cum_std[k], cum_br[k])
    end
end

main()
