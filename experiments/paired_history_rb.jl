# julia --startup-file=no experiments/paired_history_rb.jl
# 相関光源ゲイン: 共通ショック w を事後平均で積分消去する
# Rao-Blackwell / 条件付き MC 推定量の全列挙 (paired_history_gain.jl の拡張)。
using Test, Printf

# a_k = 1 + (rho*w + q*e_k)/4, w,e_k in +/-1, rho^2 + q^2 = 1。
gain(rho, qq, w, e) = [1 + (rho*w + qq*e[k]) / 4 for k in 1:3]

const COUNTS = [c for c in Iterators.product(0:2, 0:2, 0:2) if sum(c) == 2]
const WORLDS = [(w, (e0, e1, e2)) for w in (-1, 1)
                for e0 in (-1, 1) for e1 in (-1, 1) for e2 in (-1, 1)]

fact_prod(c) = prod(factorial, c)

# データ (履歴件数 h, 観測集合 O, 観測ゲイン g) のもとで
# E[sum_k h_k g_k | data]。w と未観測 e を、観測ゲインに一致する世界に
# 絞り込んで一様平均する (事前は w,e が独立 +/-1)。
function posterior_mean(rho, qq, h, O, g)
    Tsum = 0//1
    cnt = 0
    for (w2, f) in WORLDS
        g2 = gain(rho, qq, w2, f)
        if all(g2[k] == g[k] for k in O)
            Tsum += sum(h[k] * g2[k] for k in 1:3)
            cnt += 1
        end
    end
    return Tsum / cnt
end

@testset "Rao-Blackwell posterior mean for correlated gains" begin
    # (rho, q, bulk, comp, RB) は node 全列挙で検証した MSE。
    expected = (
        (0//1,    1//1,    0.1203704, 0.0740741, 0.0740741),
        (7//25,   24//25,  0.1152889, 0.0748000, 0.0682667),
        (3//5,    4//5,    0.0970370, 0.0774074, 0.0474074),
        (4//5,    3//5,    0.0788889, 0.0800000, 0.0266667),
        (1//1,    0//1,    0.0555556, 0.0833333, 0.0000000),
    )
    for (rho, qq, ebulk, ecomp, erb) in expected
        mse_bulk = 0//1
        mse_comp = 0//1
        mse_rb = 0//1
        for (w, e) in WORLDS
            g = gain(rho, qq, w, e)
            for h in COUNTS, m in COUNTS
                p = (1//2) * (1//8) *
                    (2//(fact_prod(h) * 9)) * (2//(fact_prod(m) * 9))
                O = [k for k in 1:3 if m[k] > 0]
                ahat = [k in O ? g[k] : 1//1 for k in 1:3]
                bulk = 2 * sum(ahat) / 3
                comp = sum(h[k] * ahat[k] for k in 1:3)
                exact = sum(h[k] * g[k] for k in 1:3)
                that = posterior_mean(rho, qq, h, O, g)
                mse_bulk += p * (bulk - exact)^2
                mse_comp += p * (comp - exact)^2
                mse_rb += p * (that - exact)^2
            end
        end
        @test isapprox(Float64(mse_bulk), ebulk; atol=1e-5)
        @test isapprox(Float64(mse_comp), ecomp; atol=1e-5)
        @test isapprox(Float64(mse_rb), erb; atol=1e-5)
        # Rao-Blackwell/Jensen: 事後平均は同じデータの推定量以下。
        @test mse_rb <= mse_comp
        @test mse_rb <= mse_bulk
        # rho=0 では未観測 g_j の事後平均が事前平均 1 なので成分別と一致。
        if rho == 0//1
            @test mse_rb == mse_comp
        end
        # rho=1, q=0 では 1 サンプルで w が一意に分かり全ゲインが既知。
        if (rho, qq) == (1//1, 0//1)
            @test mse_rb == 0
        end
        @printf("rho=%s q=%s: bulk=%.6f comp=%.6f RB=%.6f  RB/comp=%.4f\n",
                string(rho), string(qq), Float64(mse_bulk), Float64(mse_comp),
                Float64(mse_rb), Float64(mse_rb / mse_comp))
    end
end
