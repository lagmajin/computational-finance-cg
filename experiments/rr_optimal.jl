# 最適ロシアンルーレット: 残りの分散とコストに基づく生存確率
#
#   q = min(1, √(λ · w² · S_m / (m + 1)))
#
# S_m は残り m バウンスの寄与の二次モーメント (パイロット推定)、
# m + 1 は残りコストの近似。λ を掃引して効率 (分散×コスト) を比較する。
#
#   julia --project=. experiments/rr_optimal.jl

using ComputationalFinanceCG
using Random
using Printf

function stats(f, n)
    s = 0.0
    s2 = 0.0
    c = 0.0
    for _ in 1:n
        v, cost = f()
        s += v
        s2 += v * v
        c += cost
    end
    m = s / n
    v = (s2 / n - m * m) * n / (n - 1)
    return (mean = m, var = v, cost = c / n)
end

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    l = 6
    rng = Xoshiro(1)

    # パイロット: 残りの寄与の二次モーメント S_m
    npilot = 50_000
    S = zeros(l + 1)
    for _ in 1:npilot
        vals = path_values(scene, rng, l)
        rem = 0.0
        for b in l:-1:0
            rem += vals[b + 1]
            S[b + 1] += rem * rem
        end
    end
    S ./= npilot

    n = 200_000
    r0 = stats(() -> (delta_sample(scene, rng, l), l + 1), n)
    @printf("素朴: 平均 = %.5f, 分散 = %.3e, コスト = %d\n", r0.mean, r0.var, l + 1)
    @printf("%8s %10s %12s %8s %9s\n", "手法", "平均", "分散", "コスト", "効率比")
    ra = stats(() -> delta_sample_rr(scene, rng, l; q = :albedo), n)
    @printf("%8s %10.5f %12.3e %8.2f %9.2f\n", "q=albedo", ra.mean, ra.var, ra.cost,
            (r0.var * r0.cost) / (ra.var * ra.cost))
    for lambda in (0.01, 0.1, 1.0, 10.0)
        rr = stats(() -> delta_sample_rr_opt(scene, rng, l, S; lambda = lambda), n)
        @printf("%8s %10.5f %12.3e %8.2f %9.2f\n", "λ=$(lambda)", rr.mean, rr.var,
                rr.cost, (r0.var * r0.cost) / (rr.var * rr.cost))
    end

    # 頂点ごとの条件付き S (z 座標で層別) で再挑戦
    bins = 4
    Scond = conditional_second_moments(scene, rng, l; npilot = 50_000, bins = bins)
    @printf("\n条件付き S (%d 層) による最適 RR:\n", bins)
    for lambda in (0.01, 0.1, 1.0, 10.0)
        rr = stats(() -> delta_sample_rr_cond(scene, rng, l, Scond, bins;
                                             lambda = lambda), n)
        @printf("%8s %10.5f %12.3e %8.2f %9.2f\n", "λc=$(lambda)", rr.mean, rr.var,
                rr.cost, (r0.var * r0.cost) / (rr.var * rr.cost))
    end
end

main()
