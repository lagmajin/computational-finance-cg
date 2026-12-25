# julia --startup-file=no experiments/median_of_means_robust.jl
# Median-of-means (MoM) の exact core: 有限分散のみで sub-Gaussian 的な集中を与える頑健平均。
# 金融の頑健推定・外れ値耐性（heavy-tail P&L）と同じ構造で、CG の firefly/outlier が
# sample mean を壊す問題に対応する。Hoeffding は幅 R、Bernstein は Var+M(有界) を要するが、
# MoM は「分散有限」だけで、裾が重くても大外れ値に強い推定量になる。
# weight_clipping_bias_variance.jl（クリップでバイアスを入れて分散を下げる）とは別に、
# 推定量自体を頑健化する方向。Kish ESS が「実効本数」を測るのに対し、MoM は少数の汚染サンプルを隔離する。
using Test, Printf

block_mean(xs) = sum(xs) / length(xs)

function median_of_means(xs, k)
    n = length(xs)
    @assert n % k == 0
    b = n ÷ k
    means = sort([block_mean(xs[(j-1)*b+1:j*b]) for j in 1:k])
    return means[cld(k, 2)]
end

sample_mean(xs) = sum(xs) / length(xs)

# 有限離散分布 outcomes = [(value, prob), ...] 上の n サンプルを全列挙して f(xs,p) を呼ぶ。
function for_each_sample(f, outcomes, n)
    m = length(outcomes)
    idx = ones(Int, n)
    while true
        xs = [outcomes[idx[i]][1] for i in 1:n]
        p = prod(outcomes[idx[i]][2] for i in 1:n)
        f(xs, p)
        pos = n
        while pos >= 1 && idx[pos] == m
            idx[pos] = 1
            pos -= 1
        end
        pos < 1 && break
        idx[pos] += 1
    end
end

function exact_prob(predicate, outcomes, n)
    s = 0.0
    for_each_sample(outcomes, n) do xs, p
        predicate(xs) && (s += p)
    end
    return s
end

function exact_moment(estimator, outcomes, n)
    s = 0.0
    for_each_sample(outcomes, n) do xs, p
        s += p * estimator(xs)
    end
    return s
end

@testset "Median-of-means robustness vs sample mean under firefly outliers" begin
    # Firefly/heavy-tail toy: 99% は 0、1% は 100（1 本の外れ値が平均を壊す）。
    # mu=1, Var=99。範囲 R=100 なので Hoeffding は緩い。
    outcomes = [(0.0, 0.99), (100.0, 0.01)]
    mu = 0.01 * 100.0
    varX = 0.01 * 100.0^2 - mu^2
    @test isapprox(mu, 1.0; atol=1e-12)
    @test isapprox(varX, 99.0; atol=1e-12)

    n = 9
    k = 3
    b = 3

    # sample mean は不偏。
    @test isapprox(exact_moment(xs -> sample_mean(xs), outcomes, n), mu; atol=1e-10)

    # outlier sensitivity: 1 本でも 100 が入ると mean >= 100/9 = 11.11、偏差 >=10.11。
    t = 10.0
    p_outlier_any = 1 - 0.99^n
    p_mean_bad = exact_prob(xs -> abs(sample_mean(xs) - mu) >= t, outcomes, n)
    @test isapprox(p_mean_bad, p_outlier_any; atol=1e-10) # この閾値では「>=1 本 outlier」と同値
    @test isapprox(p_mean_bad, 0.08648; atol=5e-4)

    # MoM: ブロック（サイズ3）に outlier が 1 本でも入るとそのブロック平均は >=100/3。
    # median が壊れるのは 3 ブロック中 >=2 ブロックが汚染されたとき。
    q_block = 1 - 0.99^b # ブロックが汚染される確率
    p_mom_bad_analytic = 3 * q_block^2 * (1 - q_block) + q_block^3 # Binomial(3,q)>=2
    p_mom_bad = exact_prob(xs -> abs(median_of_means(xs, k) - mu) >= t, outcomes, n)
    @test isapprox(q_block, 0.029701; atol=5e-5)
    @test isapprox(p_mom_bad, p_mom_bad_analytic; atol=1e-10)
    @test isapprox(p_mom_bad, 0.002638; atol=5e-5)

    # MoM は mean より大幅に頑健（この閾値で 8.65% -> 0.26%）。
    @test p_mom_bad < p_mean_bad / 20

    # MoM は一般に不偏ではない。この片側 firefly では大半のサンプルで median block が 0 になり、
    # 期待値は mu=1 よりかなり下に偏る（頑健性と引き替えのバイアス）。
    mom_mean = exact_moment(xs -> median_of_means(xs, k), outcomes, n)
    @test mom_mean < mu
    @test isapprox(mom_mean, 0.0865; atol=0.01)

    # 1-block contamination は median が吸収する（median block は 0 のまま、偏差 1）。
    # 0 outlier: deviation 1. 1-block contaminated: median 0, deviation 1. 2-block: median 100/3.
    p_zero_outlier = 0.99^n
    p_one_block = 3 * q_block * (1 - q_block)^2
    p_mom_bad_2 = exact_prob(xs -> abs(median_of_means(xs, k) - mu) >= 2.0, outcomes, n)
    p_mean_bad_2 = exact_prob(xs -> abs(sample_mean(xs) - mu) >= 2.0, outcomes, n)
    @test isapprox(p_mom_bad_2, 1 - p_zero_outlier - p_one_block; atol=1e-10)
    @test p_mom_bad_2 < p_mean_bad_2

    # 6) k を変えるトレードオフ: k=1 は mean、k=n は sample median。
    p_mom_k1 = exact_prob(xs -> abs(median_of_means(xs, 1) - mu) >= t, outcomes, n) # = mean
    p_mom_k9 = exact_prob(xs -> abs(median_of_means(xs, 9) - mu) >= t, outcomes, n) # sample median
    @test isapprox(p_mom_k1, p_mean_bad; atol=1e-10)
    p_median_bad = exact_prob(xs -> abs(sort(xs)[5] - mu) >= t, outcomes, n)
    @test isapprox(p_mom_k9, p_median_bad; atol=1e-10)
    # sample median: |median-mu|>=10 となるのは median が 100 のとき（>=5 個が outlier）で極小。
    @test p_mom_k9 < p_mom_bad

    @printf("MoM firefly toy (p=0.01*100, n=%d,k=%d): P(|mean-mu|>=%.0f)=%.5f (1 outlier enough); P(|MoM-mu|>=%.0f)=%.5f (need >=2 bad blocks, q_block=%.5f); ratio=%.3f; MoM mean=%.4f; k=1(mean)=%.5f k=3=%.5f k=9(median)=%.6f\n",
            n, k, t, p_mean_bad, t, p_mom_bad, q_block, p_mom_bad / p_mean_bad, mom_mean, p_mom_k1, p_mom_bad, p_mom_k9)
end
