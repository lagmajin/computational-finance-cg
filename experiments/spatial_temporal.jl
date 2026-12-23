# 空間再利用を β* 混合へ統合: 時間軸と空間軸の MSE 測定
#
# ターゲット画素 x0 の現在値 K、時間履歴 T (過去の K の平均)、
# 空間履歴 Sp (隣接画素 x0+d の値、同じシード)。
# 各ポリシーで β をモーメントから決め、MSE = mean((推定 - μ)²) を測る。
# 最後に 3 推定値 (K, T, Sp) の BLUE と比較する。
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

# 与えられた (K, Y) に対する最適混合の MSE
function blend_mse(K, Y, mu)
    VK = var(K)
    VY = var(Y)
    C = cov(K, Y)
    b = mean(Y) - mu
    den = VK + VY - 2C + b^2
    beta = den > 1e-12 ? clamp((VK - C) / den, 0.0, 1.0) : 0.5
    mse = mean(((1 - beta) .* K .+ beta .* Y .- mu) .^ 2)
    return (beta = beta, mse = mse)
end

function main()
    base = GlassScene(; center = (0.2, 0.3, 0.2))
    x0 = 0.6
    d = 0.2
    n = 20_000
    rng = Xoshiro(7)
    K = zeros(n)
    Sp = zeros(n)
    for t in 1:n
        sd = rand(rng, UInt64)
        K[t] = fval(base, x0, sd)
        Sp[t] = fval(base, x0 + d, sd)
    end
    mu = mean(K)
    T = zeros(n)
    c = 0.0
    for t in 1:n
        T[t] = t > 1 ? c / (t - 1) : 0.0
        c += K[t]
    end
    lo = 101

    @printf("μ = %.5f\n%12s %10s %12s\n", mu, "ポリシー", "β/重み", "MSE")
    m1 = mean((K[lo:end] .- mu) .^ 2)
    @printf("%12s %10s %12.3e\n", "K のみ", "-", m1)
    r2 = blend_mse(K[lo:end], T[lo:end], mu)
    @printf("%12s %10.3f %12.3e\n", "K + 時間", r2.beta, r2.mse)
    r3 = blend_mse(K[lo:end], Sp[lo:end], mu)
    @printf("%12s %10.3f %12.3e\n", "K + 空間", r3.beta, r3.mse)
    Ym = (T[lo:end] .+ Sp[lo:end]) ./ 2
    r4 = blend_mse(K[lo:end], Ym, mu)
    @printf("%12s %10.3f %12.3e\n", "K + 両方", r4.beta, r4.mse)

    # 3 推定値の BLUE (バイアス制約付き / なし)
    X = hcat(K[lo:end], T[lo:end], Sp[lo:end])
    m = vec(mean(X; dims = 1))
    Sg = cov(X)
    iS = inv(Sg)
    A = hcat(ones(3), m .- mu)
    w = iS * A * inv(transpose(A) * iS * A) * [1.0, 0.0]
    w2 = iS * ones(3) / (transpose(ones(3)) * iS * ones(3))
    for (name, ww) in (("BLUE 制約付き", w), ("BLUE 無制約", w2))
        est = X * ww
        @printf("%12s %10s %12.3e\n", name, string(round.(ww; digits = 3)),
                mean((est .- mu) .^ 2))
    end
end

main()
