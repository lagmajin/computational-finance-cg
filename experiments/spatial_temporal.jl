# d=0.2 の空間履歴の突出は幾何依存か?
#
# x0 を変えてオフセット掃引 (m=2) を繰り返す。
# 突出が d=0.2 に固定なら共有シード由来の構造、
# x0 とともに動くなら幾何依存。
#
#   julia --project=. experiments/spatial_temporal.jl

using ComputationalFinanceCG
using Random
using Statistics
using LinearAlgebra
using Printf

function fval(base::GlassScene, xpix::Float64, seed::UInt64)
    return fval(base, xpix, 0.0, seed)
end

function fval(base::GlassScene, xpix::Float64, ypix::Float64, seed::UInt64)
    scene = GlassScene(base.albedo, base.env, (xpix, ypix, 0.9), (0.0, 0.0, -1.0),
                       base.center, base.radius, base.ior, base.hole_radius)
    rng = Xoshiro(seed)
    return caustic_sample(scene, rng, :hole, 0.5)[1]
end

function sweep(x0; n = 20_000, seed = 11)
    base = GlassScene(; center = (0.2, 0.3, 0.2))
    offsets = filter(d -> x0 + d <= 0.95, (0.05, 0.1, 0.15, 0.2, 0.3))
    rng = Xoshiro(seed)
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
    T = zeros(n)
    for t in 2:n
        T[t] = t > 2 ? (K[t - 1] + K[t - 2]) / 2 : K[t - 1]
    end
    @printf("x0 = %.1f (μ = %.5f):\n%6s %8s %8s %8s %12s\n", x0, mu, "d", "w_K", "w_T",
            "w_Sp", "MSE")
    best = (Inf, NaN)
    for d in offsets
        X = hcat(K[lo:end], T[lo:end], Sp[d][lo:end])
        iS = inv(cov(X))
        w = iS * ones(3) / (transpose(ones(3)) * iS * ones(3))
        mse = mean(((X * w) .- mu) .^ 2)
        mse < best[1] && (best = (mse, d))
        @printf("%6.2f %8.3f %8.3f %8.3f %12.3e\n", d, w[1], w[2], w[3], mse)
    end
    @printf("  → 最良 d = %.2f\n\n", best[2])

    # (K, T) のみの BLUE (空間を足したときの比較基準)
    X2 = hcat(K[lo:end], T[lo:end])
    iS2 = inv(cov(X2))
    w2 = iS2 * ones(2) / (transpose(ones(2)) * iS2 * ones(2))
    m_t_only = mean(((X2 * w2) .- mu) .^ 2)
    @printf("  (K,T) のみ: MSE = %.3e\n", m_t_only)

    # 全オフセットを同時に使う BLUE (近傍平均)
    cols = Any[K[lo:end], T[lo:end]]
    for d in offsets
        push!(cols, Sp[d][lo:end])
    end
    X = hcat(cols...)
    ncol = size(X, 2)
    iS = pinv(cov(X))
    w = iS * ones(ncol) / (transpose(ones(ncol)) * iS * ones(ncol))
    mse_all = mean(((X * w) .- mu) .^ 2)
    @printf("  全オフセット BLUE: MSE = %.3e, w = %s\n\n", mse_all,
            string(round.(w; digits = 3)))
end

for x0 in (0.4, 0.6, 0.8)
    sweep(x0)
end

# 2D 近傍 BLUE: (dx, dy) の近傍をまとめて使う
function sweep2d(x0; n = 20_000, seed = 11)
    base = GlassScene(; center = (0.2, 0.3, 0.2))
    offs = ((0.1, 0.0), (0.2, 0.0), (0.0, 0.1), (0.0, 0.2), (0.1, 0.1), (0.2, 0.1))
    rng = Xoshiro(seed)
    K = zeros(n)
    T = zeros(n)
    Sp = Dict(o => zeros(n) for o in offs)
    for t in 1:n
        sd = rand(rng, UInt64)
        K[t] = fval(base, x0, sd)
        for o in offs
            Sp[o][t] = fval(base, x0 + o[1], o[2], sd)
        end
    end
    mu = mean(K)
    lo = 101
    for t in 2:n
        T[t] = t > 2 ? (K[t - 1] + K[t - 2]) / 2 : K[t - 1]
    end
    function blue(columns)
        X = hcat(columns...)
        nc = size(X, 2)
        iS = pinv(cov(X))
        w = iS * ones(nc) / (transpose(ones(nc)) * iS * ones(nc))
        return mean(((X * w) .- mu) .^ 2)
    end
    m_kt = blue([K[lo:end], T[lo:end]])
    m_1d = blue([K[lo:end], T[lo:end], Sp[(0.1, 0.0)][lo:end],
                 Sp[(0.2, 0.0)][lo:end]])
    m_2d = blue([K[lo:end], T[lo:end], [Sp[o][lo:end] for o in offs]...])
    @printf("\nx0=%.1f の近傍 BLUE: (K,T) = %.3e, +1D = %.3e, +2D = %.3e\n", x0,
            m_kt, m_1d, m_2d)
end

sweep2d(0.6)

# 予算 10 サンプルの配分 (時間 n_T + 空間 10-n_T)
function sweep3(x0; n = 20_000, seed = 11, budget = 10)
    base = GlassScene(; center = (0.2, 0.3, 0.2))
    offs = 0.05 .* (1:budget)
    rng = Xoshiro(seed)
    K = zeros(n)
    Sp = [zeros(n) for _ in offs]
    for t in 1:n
        sd = rand(rng, UInt64)
        K[t] = fval(base, x0, sd)
        for (j, d) in enumerate(offs)
            Sp[j][t] = fval(base, x0 + d, sd)
        end
    end
    mu = mean(K)
    lo = 101
    cs = cumsum(K)
    ms = Float64[]
    @printf("\n予算 %d の配分 (x0=%.1f, seed=%d):\n%8s %14s\n", budget, x0, seed, "時間 n_T",
            "BLUE MSE")
    for nt in (0, 2, 5, 8, 10)
        nt <= budget || continue
        cols = Any[K[lo:end]]
        if nt > 0
            T = [t > nt ? (cs[t - 1] - (t - 1 - nt > 0 ? cs[t - 1 - nt] : 0.0)) / nt : K[max(1, t - 1)] for t in 1:n]
            push!(cols, T[lo:end])
        end
        for j in 1:(budget - nt)
            push!(cols, Sp[j][lo:end])
        end
        X = hcat(cols...)
        nc = size(X, 2)
        iS = pinv(cov(X))
        w = iS * ones(nc) / (transpose(ones(nc)) * iS * ones(nc))
        mse = mean(((X * w) .- mu) .^ 2)
        push!(ms, mse)
        @printf("%8d %14.4e\n", nt, mse)
    end
    return ms
end

ms_all = [sweep3(0.6; n = 1_000_000, seed = s, budget = 5) for s in 1:3]
@printf("\n3 シード平均 (予算 5, n_T = 0, 2, 5):\n")
for (j, nt) in enumerate((0, 2, 5))
    vals = [ms_all[k][j] for k in 1:3]
    @printf("  n_T=%2d: %.4e ± %.4e\n", nt, mean(vals), std(vals) / sqrt(3))
end
