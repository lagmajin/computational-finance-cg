# アジアンコールオプションの MLMC 価格推定 (Giles 2008 の古典例)
#
# レベル l = 2^l ステップのオイラー/ブラウン運動パス。
# 粗いレベルは細かいパスの偶数点 (ブラウン橋カップリング)。
#
#   julia --startup-file=no experiments/asian_mlmc.jl

using Random
using Statistics
using Printf

const S0 = 100.0
const K0 = 100.0
const RR = 0.05
const SIG = 0.2
const TT = 1.0

function payoff(W::Vector{Float64})
    n = length(W)
    h = TT / n
    acc = 0.0
    for j in 1:n
        acc += S0 * exp((RR - SIG^2 / 2) * (j * h) + SIG * W[j])
    end
    return max(acc / n - K0, 0.0)
end

# レベル l の (P_l, Δ_l)
function level(l::Int, rng)
    n = 1 << l
    h = TT / n
    W = cumsum(sqrt(h) .* randn(rng, n))
    p = payoff(W)
    l == 0 && return (p, p)
    pc = payoff(W[2:2:end])
    return (p, p - pc)
end

function reference(n = 50_000, l = 10)
    rng = Xoshiro(7)
    s = 0.0
    s2 = 0.0
    for _ in 1:n
        p, _ = level(l, rng)
        s += p
        s2 += p * p
    end
    m = s / n
    return (m = m, se = sqrt(max(s2 / n - m^2, 0.0) / n), v = max(s2 / n - m^2, 0.0))
end

function mlmc(eps; L = 8, pilot = 1000, seed = 1)
    rng = Xoshiro(seed)
    V = zeros(L + 1)
    for l in 0:L
        s = 0.0
        s2 = 0.0
        for _ in 1:pilot
            _, d = level(l, rng)
            s += d
            s2 += d * d
        end
        m = s / pilot
        V[l + 1] = max(s2 / pilot - m^2, 0.0)
    end
    C = [2.0^l for l in 0:L]
    S = sum(sqrt.(V .* C))
    M = max.(1, ceil.(Int, 2 / eps^2 .* sqrt.(V ./ C) .* S))
    est = 0.0
    for l in 0:L
        s = 0.0
        for _ in 1:M[l + 1]
            _, d = level(l, rng)
            s += d
        end
        est += s / M[l + 1]
    end
    return (est = est, cost = sum(M .* C), S = S)
end

function main()
    ref = reference()
    @printf("参照値 = %.4f ± %.4f (レベル 10, 5 万サンプル)\n\n", ref.m, ref.se)
    @printf("%8s %10s %12s %12s %12s\n", "ε", "MLMC 推定", "MLMC コスト", "単純 MC コスト", "コスト比")
    for eps in (0.1, 0.05, 0.025)
        r = mlmc(eps)
        # 同じ RMSE を単純 MC (L=8 固定) で得るためのコスト
        plain_samples = ref.v / eps^2
        plain_cost = plain_samples * 2.0^8
        @printf("%8.3f %10.4f %12.3e %12.3e %12.2f\n", eps, r.est, r.cost,
                plain_cost, r.cost / plain_cost)
        @printf("         (誤差 = %.4f)\n", abs(r.est - ref.m))
    end
end

main()
