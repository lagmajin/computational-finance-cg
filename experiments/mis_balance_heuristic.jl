# julia --startup-file=no experiments/mis_balance_heuristic.jl
# Multiple Importance Sampling (MIS) の balance heuristic (Veach) の離散 exact core。
# I = ∑_x f(x) (基底測度は一様セル)。手法 t は密度 p_t(x) でサンプル。
# balance heuristic (n_t 本ずつ): w_t(x)=n_t p_t(x)/∑_s n_s p_s(x)。
# multi-sample 推定量 ∑_t 1/n_t ∑_{k=1}^{n_t} w_t(X_{t,k}) f(X_{t,k})/p_t(X_{t,k})
# は不偏で、単純平均 (w_t=n_t/n) より分散が小さくなりうる。片側がサポート欠落でも
# もう一方が覆えば balance heuristic は成立する (defensive mixture とは別の保証)。
using Test, Printf

function single_var(f, p, I)
    ew2 = sum(p[i] * (f[i]/p[i])^2 for i in eachindex(f))
    return ew2 - I^2
end

function balance_stats(f, ps, ns)
    I = sum(f)
    K = length(ps)
    total_mean = 0//1
    total_var = 0//1
    for t in 1:K
        p = ps[t]; n = ns[t]
        mu = 0//1; ew2 = 0//1
        for i in eachindex(f)
            den = sum(ns[s] * ps[s][i] for s in 1:K)
            den == 0 && continue
            y = (n * f[i]) / den              # w_t(x)*f(x)/p_t(x), p_t(x) でキャンセル
            if p[i] > 0
                mu += p[i] * y
                ew2 += p[i] * y^2
            end
        end
        total_mean += mu
        total_var += (ew2 - mu^2) // n
    end
    return (mean=total_mean, var=total_var, I=I)
end

function naive_mixture_var(f, ps, ns)
    # (∑ n_t/n * mean_t_hat) の分散 = ∑ (n_t/n)^2 * Var(p_t)/n_t
    I = sum(f)
    n = sum(ns)
    return sum((ns[t]//n)^2 * single_var(f, ps[t], I) // ns[t] for t in eachindex(ps))
end

@testset "MIS balance heuristic: unbiasedness, variance, and support coverage" begin
    # 2 手法・2 セル: p1 は暗いセルに偏り、p2 は明るいセルに偏る。
    f = (1, 4)
    I = sum(f)
    @test I == 5
    p1 = (4//5, 1//5)
    p2 = (2//5, 3//5)
    ps = (p1, p2)
    ns = (1, 1)

    # 単体サンプラの分散 (1 本)。
    @test single_var(f, p1, I) == 225//4     # 56.25: 暗いセル過多で明るいセルが高分散
    @test single_var(f, p2, I) == 25//6      # 4.166...
    # one-sample mixture q=(p1+p2)/2=(3/5,2/5)。
    @test single_var(f, (3//5, 2//5), I) == 50//3

    b = balance_stats(f, ps, ns)
    @test b.I == I
    @test b.mean == I                         # 不偏: 5/3 + 10/3 = 5
    # 各手法の balance 寄与: w1*f/p1 は x1 で 2/3, x2 で 1 -> mean 5/3, var 25/9。
    @test b.var == 125//18                    # 25/9 + 25/6

    # 単純平均 (同コスト n1=n2=1) は (Var1+Var2)/4 = 725/48 で balance より悪い。
    nav = naive_mixture_var(f, ps, ns)
    @test nav == 725//48
    @test b.var < nav
    # この例では「良い方だけ」(p2, 分散 25/6) には勝てないが、悪い方 p1 には大勝。
    @test b.var < single_var(f, p1, I)
    @test b.var > single_var(f, p2, I)

    # サポート欠落: どちらの手法も単体では I を被覆しないが、和集合は被覆する。
    f2 = (2, 0, 2); I2 = sum(f2)
    q1 = (3//4, 1//4, 0//1)
    q2 = (0//1, 1//4, 3//4)
    @test q1[3] == 0 && f2[3] != 0            # q1 は x3 を見ない
    @test q2[1] == 0 && f2[1] != 0            # q2 は x1 を見ない
    b2 = balance_stats(f2, (q1, q2), (1, 1))
    @test b2.mean == I2                       # balance は不偏
    @test b2.var == 8//3
    # 防御的混合 (one-sample, q=(q1+q2)/2) も不偏だが、この例では分散が大きい。
    @test single_var(f2, (3//8, 1//4, 3//8), I2) == 16//3
    @test b2.var < single_var(f2, (3//8, 1/4, 3//8), I2)

    @printf("MIS balance: mean=%s var=%.6f < naive %.6f; support-miss union mean=%s var=%.6f\n",
            string(b.mean), Float64(b.var), Float64(nav), string(b2.mean), Float64(b2.var))
end
