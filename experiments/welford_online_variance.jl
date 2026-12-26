# julia --startup-file=no experiments/welford_online_variance.jl
# Welford online mean/variance の exact core。
# 金融のストリーミング推定/リスクモニタと同じ構造で、CG のピクセル逐次推定・
# progressive rendering で「全サンプルを保持せずに」平均/分散を安定に更新する。
# naive E[x^2]-E[x]^2 は桁落ち（catastrophic cancellation）で壊れることがある。
using Test, Printf

mutable struct Welford
    n::Int
    mean::Float64
    m2::Float64
end
Welford() = Welford(0, 0.0, 0.0)

function update!(w::Welford, x)
    w.n += 1
    delta = x - w.mean
    w.mean += delta / w.n
    delta2 = x - w.mean
    w.m2 += delta * delta2
    return w
end

mean_var(w::Welford) = (mean=w.mean, var_pop=w.n > 0 ? w.m2 / w.n : 0.0, var_sample=w.n > 1 ? w.m2 / (w.n - 1) : 0.0)

function naive_mean_var(xs)
    n = length(xs)
    m = sum(xs) / n
    ex2 = sum(x^2 for x in xs) / n
    return (mean=m, var_pop=ex2 - m^2)
end

@testset "Welford online variance is numerically stable" begin
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    w = Welford()
    for x in xs
        update!(w, x)
    end
    r = mean_var(w)
    @test isapprox(r.mean, 3.0; atol=1e-12)
    @test isapprox(r.var_pop, 2.0; atol=1e-12)
    @test isapprox(r.var_sample, 2.5; atol=1e-12)

    # バッチ参照と一致
    ref = naive_mean_var(xs)
    @test isapprox(r.mean, ref.mean; atol=1e-12)
    @test isapprox(r.var_pop, ref.var_pop; atol=1e-12)

    # 桁落ちケース: 大きなオフセット + 小さい揺らぎ
    offset = 1e9
    ys = offset .+ [1.0, 2.0, 3.0, 4.0, 5.0]
    w2 = Welford()
    for y in ys
        update!(w2, y)
    end
    r2 = mean_var(w2)
    @test isapprox(r2.mean, offset + 3.0; atol=1e-6)
    @test isapprox(r2.var_pop, 2.0; atol=1e-9)

    naive2 = naive_mean_var(ys)
    @test isapprox(naive2.mean, offset + 3.0; atol=1e-6)

    # さらに厳しい桁落ち: offset=1e16 では入力自体が float64 の丸めを受けるが、
    # naive の ex2-m^2 は catastrophic cancellation で大きく壊れる。
    offset2 = 1e16
    zs = offset2 .+ [1.0, 2.0, 3.0, 4.0, 5.0]
    w3 = Welford()
    for z in zs
        update!(w3, z)
    end
    r3 = mean_var(w3)
    naive3 = naive_mean_var(zs)
    @test abs(r3.var_pop - 2.0) <= abs(naive3.var_pop - 2.0) + 1e-12
    @test !(isapprox(naive3.var_pop, 2.0; atol=1e-3))

    @printf("Welford: mean=%.1f var_pop=%.1f; offset=1e9 var_pop=%.6f; offset=1e16 Welford=%.6f naive=%.6g (catastrophic cancellation)\n",
            r.mean, r.var_pop, r2.var_pop, r3.var_pop, naive3.var_pop)
end
