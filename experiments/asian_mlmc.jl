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
const DIGITAL = Ref(false)

function payoff(W::Vector{Float64})
    n = length(W)
    h = TT / n
    acc = 0.0
    for j in 1:n
        acc += S0 * exp((RR - SIG^2 / 2) * (j * h) + SIG * W[j])
    end
    DIGITAL[] && return (acc / n > K0) ? 1.0 : 0.0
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

function mlmc(eps; L = 12, pilot = 1000, seed = 1)
    rng = Xoshiro(seed)
    V = zeros(L + 1)
    means = zeros(L + 1)
    npilot = zeros(Int, L + 1)
    S1 = zeros(L + 1)
    S2 = zeros(L + 1)
    # 第 1 相: 各レベル 50
    for l in 0:L
        for _ in 1:50
            _, d = level(l, rng)
            S1[l + 1] += d
            S2[l + 1] += d * d
        end
        npilot[l + 1] = 50
    end
    V .= max.(S2 ./ npilot .- (S1 ./ npilot) .^ 2, 0.0)
    # 第 2 相: 残り予算を √(V C) 比例で (コスト単位)
    budget = 7.0e5 * (0.05 / eps)^2
    wts = sqrt.(max.(V, 0.0) .* 2.0 .^ (0:L))
    for l in 0:L
        extra = floor(Int, (budget * wts[l + 1] / sum(wts)) / 2.0^l)
        extra <= 0 && continue
        for _ in 1:extra
            _, d = level(l, rng)
            S1[l + 1] += d
            S2[l + 1] += d * d
        end
        npilot[l + 1] += extra
    end
    for l in 0:L
        m = S1[l + 1] / npilot[l + 1]
        V[l + 1] = max(S2[l + 1] / npilot[l + 1] - m^2, 0.0)
        means[l + 1] = m
    end
    # V_l を幾何減衰で平滑化 (パイロットを削ったレベルだけ置換)
    ls = collect(0:L)
    logs = log.(max.(V, 1e-30))
    b1 = sum((ls .- mean(ls)) .* (logs .- mean(logs))) / sum((ls .- mean(ls)) .^ 2)
    b0 = mean(logs) - b1 * mean(ls)
    vfit = exp.(b0 .+ b1 .* ls)
    for l in 0:L
        if npilot[l + 1] < pilot
            V[l + 1] = vfit[l + 1]
        end
    end
    C = [2.0^l for l in 0:L]
    S = sum(sqrt.(V .* C))
    M = max.(1, ceil.(Int, 2 / eps^2 .* sqrt.(V ./ C) .* S))
    est = 0.0
    samples = [Float64[] for _ in 0:L]
    for l in 0:L
        for _ in 1:M[l + 1]
            _, d = level(l, rng)
            push!(samples[l + 1], d)
        end
        est += mean(samples[l + 1])
    end
    # バッチ平均で達成 RMSE を推定
    B = 10
    batch_est = zeros(B)
    for bi in 1:B
        acc = 0.0
        for l in 0:L
            m = length(samples[l + 1])
            idx = ((bi - 1) * m ÷ B + 1):(bi * m ÷ B)
            isempty(idx) || (acc += mean(@view samples[l + 1][idx]))
        end
        batch_est[bi] = acc
    end
    rmse_ach = std(batch_est) / sqrt(B)
    # 単純 MC (バイアス制御): 尾の推定 (同一パス上の差の平均) + 2se が ε/√2 以下
    lp = L
    for l in 1:L
        tail = sum(means[(l + 1):end])
        setail = sqrt(sum(V[(l + 1):end] ./ npilot[(l + 1):end]))
        if abs(tail) + 2 * setail <= eps / sqrt(2)
            lp = l
            break
        end
    end
    plain_cost = 2 * V[lp + 1] / eps^2 * 2.0^lp
    return (est = est, cost = sum(M .* C), S = S, plain = plain_cost, Lp = lp,
            rmse = rmse_ach)
end

function report(digital::Bool)
    DIGITAL[] = digital
    @printf("\n=== %s ===\n", digital ? "ディジタル" : "コール")
    ref = reference()
    @printf("参照値 = %.4f ± %.4f (レベル 10, 5 万サンプル)\n\n", ref.m, ref.se)
    epses = (0.1, 0.05, 0.025)
    mc_log = Float64[]
    ml_log = Float64[]
    @printf("%8s %10s %12s %12s %12s %6s\n", "ε", "MLMC 推定", "MLMC コスト",
            "単純 MC", "コスト比", "Lp")
    for eps in epses
        r = mlmc(eps)
        push!(mc_log, log(r.plain))
        push!(ml_log, log(r.cost))
        corr = (r.rmse / (eps / sqrt(2)))^2
        @printf("%8.3f %10.4f %12.3e %12.3e %12.2f %6d  達成RMSE = %.4f, 補正コスト = %.3e\n",
                eps, r.est, r.cost, r.plain, r.cost / r.plain, r.Lp, r.rmse,
                r.cost * corr)
        @printf("         (誤差 = %.4f)\n", abs(r.est - ref.m))
    end
    # スケーリング指数の実測 (log-log 傾き)
    slope(x) = -(x[end] - x[1]) / (log(epses[end]) - log(epses[1]))
    @printf("\n実測のスケーリング指数: MLMC ≈ %.2f, 単純 MC ≈ %.2f\n", slope(ml_log),
            slope(mc_log))
end

report(false)
report(true)