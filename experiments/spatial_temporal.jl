# 空間履歴が時間履歴と独立な情報を持つ条件の探索
#
# ターゲット画素 x0 の現在値 K、時間履歴 T (直近 m 個の平均)、
# 空間履歴 Sp (隣接画素 x0+d の値、同じシード)。
# (m, d) を変えて 3 推定値の BLUE 重みと MSE を測る。
#
#   julia --project=. experiments/spatial_temporal.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function fval(base::GlassScene, xpix::Float64, seed::UInt64)
    scene = GlassScene(base.albedo, base.env, (xpix, 0.0, 0.9), (0.0, 0.0, -1.0),
                       base.center, base.radius, base.ior, base.hole_radius)
    rng = Xoshiro(seed)
    return caustic_sample(scene, rng, :hole, 0.5)[1]
end

function blend_mse(K, Y, mu)
    VK = var(K)
    VY = var(Y)
    C = cov(K, Y)
    b = mean(Y) - mu
    den = VK + VY - 2C + b^2
    beta = den > 1e-12 ? clamp((VK - C) / den, 0.0, 1.0) : 0.5
    return (beta = beta, mse = mean(((1 - beta) .* K .+ beta .* Y .- mu) .^ 2))
end

function main()
    base = GlassScene(; center = (0.2, 0.3, 0.2))
    x0 = 0.6
    n = 20_000
    rng = Xoshiro(11)
    offsets = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
    K = zeros(n)
    Sp = Dict(d => zeros(n) for d in offsets)
    for t in 1:n
        sd = rand(rng, UInt64)
        K[t] = fval(base, x0, sd)
        for d in offsets
            Sp[d][t] = fval(base, x0 + d, sd)
        end
    end
    mu = mean(K)
    lo = 101
    cs = cumsum(K)
    @printf("μ = %.5f\n%8s %6s %8s %8s %8s %8s %12s\n", mu, "m", "d", "w_K", "w_T",
            "w_Sp", "β(時間)", "MSE(BLUE)")
    for m in (2, 10), d in offsets
        T = zeros(n)
        for t in 2:n
            mm = min(m, t - 1)
            T[t] = (cs[t - 1] - (t - 1 - mm > 0 ? cs[t - 1 - mm] : 0.0)) / mm
        end
        X = hcat(K[lo:end], T[lo:end], Sp[d][lo:end])
        iS = inv(cov(X))
        w = iS * ones(3) / (transpose(ones(3)) * iS * ones(3))
        est = X * w
        rb = blend_mse(K[lo:end], T[lo:end], mu)
        @printf("%8d %6.2f %8.3f %8.3f %8.3f %8.3f %12.3e\n", m, d, w[1], w[2],
                w[3], rb.beta, mean((est .- mu) .^ 2))
    end
end

main()
