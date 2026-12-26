# julia --startup-file=no experiments/bootstrap_se.jl
# Efron ブートストラップ (復元抽出) の exact core。
# 標本 [0,1,2] (n=3) から復元あり n 個を全 3^3=27 通り列挙し、ブートストラップ標本平均の
# 分布・平均・分散を厳密 Rational で計算する。jackknife_bias.jl が LOO のバイアス補正、
# subsampling_ci.jl が非復元サブサンプル CI なのに対し、bootstrap は復元リサンプリングで
# 統計量の標本分布/SE を非パラメトリックに推定する。
using Test, Printf

# 全 n^n 個の復元リサンプル (index は base-K 桁で列挙) の平均を累積。
function bootstrap_mean_moments(xs)
    K = length(xs)
    n = K
    B = K^n
    w = 1//B
    emean = 0//1
    emean2 = 0//1
    for mask in 0:(B-1)
        m = mask
        s = 0//1
        for _ in 1:n
            digit = m % K
            m = div(m, K)
            s += xs[digit+1]
        end
        xbar_star = s / n
        emean += w * xbar_star
        emean2 += w * xbar_star^2
    end
    return (B=B, mean=emean, mean2=emean2, var=emean2 - emean^2)
end

@testset "Bootstrap: with-replacement resample mean distribution and SE" begin
    xs = [0//1, 1//1, 2//1]
    n = length(xs)
    xbar = sum(xs) / n
    @test xbar == 1

    # 経験分布の分散 (分母 n, MLE): s2 = (1/n) Σ (xi-xbar)^2 = 2/3。
    s2 = sum((x - xbar)^2 for x in xs) / n
    @test s2 == 2//3

    r = bootstrap_mean_moments(xs)
    @test r.B == 27

    # ブートストラップ平均は元の標本平均に一致 (E_*[Xbar*]=Xbar)。
    @test r.mean == xbar
    @test r.mean == 1

    # 標本平均のブートストラップ分散 = s2/n = 2/9 (復元 iid リサンプルの平均分散)。
    @test r.var == s2 / n
    @test r.var == 2//9
    @test r.mean2 == 11//9

    # ブートストラップ SE = sqrt(2/9) (Float 参照)。
    se = sqrt(Float64(r.var))
    @test isapprox(se, sqrt(2)/3; atol=1e-12)

    # jackknife LOO とは別手法: 同じ [0,1,2] でも LOO は n 個の除外標本、bootstrap は n^n 復元。
    # (jackknife_bias.jl: LOO θ [9/4,1,1/4], 補正 2/3。ここでは平均の SE/分布が目的。)
    @test r.B > n

    @printf("Bootstrap: n=%s B=%s resamples of [0,1,2]; E_*[mean*]=%s (=xbar), Var_*(mean*)=%s=s2/n, SE=%.4f; with-replacement vs jackknife LOO bias\n",
            n, r.B, string(r.mean), string(r.var), se)
end
