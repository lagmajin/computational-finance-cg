# julia --startup-file=no experiments/inverse_binomial_stopping.jl
# 逆二項（負の二項）待ち時間の exact core: 「固定 n 本で k hit を待つ」ではなく
# 「k hit するまで打つ」逆サンプリングの性質。
# 金融の信用事象/保険請求の到着待ち・希少事象のシミュレーション予算と同じ構造で、
# MLMC 深レベルのゼロヒット（tail_risk_floor.jl は固定 n の miss 確率）に対し、
# 「最低 1 hit/ k hit を観測するまでに必要な本数」を与える。
# SPRT/e-process が逐次の停止則なら、これは停止条件を hit 数で置いた計画コア。
using Test, Printf

# 負の二項 NB(k,p): k 回目の成功を得るまでの試行回数 N (成功回数も含む)。
# P(N = n) = C(n-1, k-1) p^k (1-p)^(n-k), n=k,k+1,...
nb_pmf(n, k, p) = binomial(n - 1, k - 1) * p^k * (1 - p)^(n - k)
# 幾何分布（k=1）はその特例: P(N=n)=p (1-p)^(n-1)。
geom_pmf(n, p) = p * (1 - p)^(n - 1)

nb_mean(k, p) = k / p
nb_var(k, p) = k * (1 - p) / p^2

# k hit までの試行が n 以下で済む確率 = n 本中に k hit 以上出る確率。
function nb_cdf_le(n, k, p)
    s = 0.0
    for j in k:n
        s += nb_pmf(j, k, p)
    end
    return s
end

# 二項 tail: P(Bin(n,p) >= k)。
binom_tail_ge(n, k, p) = sum(binomial(n, j) * p^j * (1 - p)^(n - j) for j in k:n)

@testset "Inverse binomial (negative binomial) waiting time" begin
    # 1) 幾何分布 k=1: 平均 1/p。
    p = 0.01
    @test isapprox(nb_mean(1, p), 100.0; atol=1e-12)
    @test isapprox(nb_var(1, p), (1 - p) / p^2; atol=1e-12)
    @test isapprox(geom_pmf(1, p), p; atol=1e-12)
    @test isapprox(geom_pmf(10, p), p * (1 - p)^9; atol=1e-12)

    # pmf 正規化（十分大きな打ち切りで ~1）。
    for (k, pp) in ((1, 0.1), (2, 0.1), (3, 0.2))
        tail = sum(nb_pmf(n, k, pp) for n in k:(k + 5000))
        @test isapprox(tail, 1.0; atol=1e-8)
    end

    # 2) 基本恒等式: P(N_k <= n) = P(Bin(n,p) >= k)（待ち時間と二項の双対）。
    for (n, k, pp) in ((20, 1, 0.1), (20, 3, 0.1), (50, 2, 0.05), (15, 4, 0.2))
        @test isapprox(nb_cdf_le(n, k, pp), binom_tail_ge(n, k, pp); atol=1e-10)
    end

    # 3) tail_risk_floor との接続: k=1, P(N_1 <= n)=1-(1-p)^n。
    p40 = 0.000054
    n = 2000
    p_hit = 1 - (1 - p40)^n
    @test isapprox(nb_cdf_le(n, 1, p40), p_hit; atol=1e-12)
    @test isapprox(p_hit, 0.1024; atol=2e-3) # 既知の ~10.2%（miss ~89.8%）

    # 1 hit を 95% 確率で得るための n は tail floor と一致（k=1 なので二項係数不要）。
    n95 = ceil(Int, log(0.05) / log(1 - p40)) # floor: miss<=5%
    @test n95 == 55476
    @test 1 - (1 - p40)^n95 >= 0.95
    @test 1 - (1 - p40)^(n95 - 1) < 0.95

    # 4) k hit を得る計画: 平均と分散が k に比例。
    @test isapprox(nb_mean(3, p40), 3 / p40; atol=1e-6)
    @test isapprox(nb_var(3, p40), 3 * (1 - p40) / p40^2; atol=1e-2)
    # k を増やすと必要本数は増えるが、相対ばらつき sqrt(Var)/mean = sqrt((1-p)/(k)) は下がる。
    rel_cv(k, pp) = sqrt((1 - pp) / k)
    @test rel_cv(1, p40) > rel_cv(10, p40)
    @test rel_cv(10, p40) > rel_cv(100, p40)

    # 5) 深いレベルの実感: p=0.01 (active) なら 1 hit 平均 100 本、5 hit 平均 500 本。
    @test isapprox(nb_mean(1, 0.01), 100.0; atol=1e-12)
    @test isapprox(nb_mean(5, 0.01), 500.0; atol=1e-12)
    # k=1 hit を 95% で得る本数: ceil(log(0.05)/log(0.99))=299（tail_risk_floor と同値）
    @test ceil(Int, log(0.05) / log(1 - 0.01)) == 299
    @test nb_cdf_le(299, 1, 0.01) >= 0.95
    @test nb_cdf_le(298, 1, 0.01) < 0.95

    @printf("Inverse binomial: p=%.2e mean N_1=%.0f; n=2000 P(hit>=1)=%.4f (miss=%.4f); n95(1 hit)= %d; p=0.01 N_1 mean=%.0f n95=%d N_5 mean=%.0f CV(k=1)=%.2f CV(k=10)=%.3f\n",
            p40, nb_mean(1, p40), p_hit, 1 - p_hit, n95,
            nb_mean(1, 0.01), 299, nb_mean(5, 0.01), rel_cv(1, 0.01), rel_cv(10, 0.01))
end
