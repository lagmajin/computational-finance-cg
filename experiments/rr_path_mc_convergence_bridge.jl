# julia --startup-file=no experiments/rr_path_mc_convergence_bridge.jl
# FE->CG 橋渡し (MC 収束編): ロシアンルーレット経路サンプラの種固定 Monte Carlo 検証。
#
# 解析バックボーン light_path_rr_bridge.jl (平均不偏) と rr_path_variance_ess_bridge.jl
# (二次モーメント/ESS) の exact 値に対し、実際の RR 付き経路トレーシング推定量を固定 seed・
# 大 N でサンプリングし、平均・標本分散・MC 標準誤差を突合する。実トレーサ/クラウド MIMC の
# ローカル縮小版。N=2, albedo rho=1/2, h=1 の単純経路:
#   t0 で h を測定後 RR。終了 (確率 1-q) なら C=h。生存 (q) なら throughput を rho/q に補償し
#   t1 で h*rho/q を測定して強制終了 -> C=h+h rho/q。
# exact: E[C]=h(1+rho)=3/2 (q 非依存), Var=h^2 rho^2 (1-q)/q; q=1/2 -> 1/4, q=3/4 -> 1/12。
using Test, Printf, Random

# 1 本の RR 光経路をサンプリング (N バウンス, 最大 N-1 回 RR)。
function rr_path_sample(rng; N, rho, h, q)
    W = 1.0
    score = 0.0
    for t in 0:N-1
        score += h*W                       # 頂点 t のカメラ測定
        if t == N-1
            break                          # 最大バウンスで強制終了
        end
        if rand(rng) > q                   # RR 終了 (確率 1-q): 未来なし
            break
        end
        W = W*rho/q                        # 生存: albedo 通過 + 1/q 尤度比重み補償
    end
    return score
end

@testset "FE->CG bridge: seeded RR path MC converges to exact mean and variance" begin
    rng = MersenneTwister(20261225)
    Npaths = 300_000
    N, rho, h = 2, 1//2, 1

    # exact 解析基準 (Rational): 平均 3/2, 分散 q=1/2 -> 1/4, q=3/4 -> 1/12。
    mu_exact = 3//2
    var_exact(q) = h^2 * rho^2 * (1-q)/q

    results = Dict{Float64,Tuple{Float64,Float64}}()
    for q in (1/2, 3/4)
        s = [rr_path_sample(rng; N=N, rho=Float64(rho), h=Float64(h), q=q) for _ in 1:Npaths]
        m = sum(s)/length(s)
        v = sum((x-m)^2 for x in s)/(length(s)-1)
        results[q] = (m, v)
        se = sqrt(v/length(s))

        # 平均は exact 3/2 に収束 (固定 seed・大 N で統計的に十分安全な閾値)。
        @test abs(m - Float64(mu_exact)) < 0.02
        # 標本分散は exact Var に近い (緩いが N 大で十分タイト)。
        @test abs(v - Float64(var_exact(Rational(q)))) < 0.03
        @printf("RR MC q=%.2f: mean=%.5f (exact %s), var=%.5f (exact %s), MC SE=%.5f, N=%d\n",
                q, m, string(mu_exact), v, string(var_exact(Rational(q))), se, Npaths)
    end

    m_lo, v_lo = results[1/2]
    m_hi, v_hi = results[3/4]
    # 生存 q を下げる (1/q 重み) と分散増: 0.25 > 0.0833 の順序が MC でも安定。
    @test v_lo > v_hi
    @test abs(m_lo - Float64(mu_exact)) < 0.02
    @test abs(m_hi - Float64(mu_exact)) < 0.02

    @printf("Variance ratio MC: Var(q=1/2)=%.4f > Var(q=3/4)=%.4f; both means -> 1.5 (RR unbiased, 1/q compensates survival)\n",
            v_lo, v_hi)
end
