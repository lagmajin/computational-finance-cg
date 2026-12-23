# 多指数モンテカルロ (MIMC) - 箱型シーン
#
# 2 つのレベル軸:
#   l1: バウンス数 (打ち切り)          コスト因子 l1 + 1
#   l2: 環境光 NEE の角度層別数 2^l2   コスト因子 2^l2
# コストモデル: C_{l1,l2} = (l1 + 1) * 2^{l2}
#
# 混合差分: Δ_{l1,l2} = P_{l1,l2} - P_{l1-1,l2} - P_{l1,l2-1} + P_{l1-1,l2-1}
#                   = w_{l1} * (nee_{l2} - nee_{l2-1})(x_{l1})
# テレスコーピングにより Σ_{i≤(L1,L2)} Δ_i = P_{L1,L2}。

@inline cross3(a::Vec3, b::Vec3) =
    (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# n に直交する正規直交基底
@inline function onb(n::Vec3)
    t = abs(n[1]) > 0.9 ? (0.0, 1.0, 0.0) : (1.0, 0.0, 0.0)
    b1 = normalize3(cross3(n, t))
    return b1, cross3(n, b1)
end

# 方向性環境光: 天頂キャップ (ω_z > 0.9) が明るい
@inline env_radiance(w::Vec3) = 1.0 + 9.0 * (w[3] > 0.9)

"""
    nee_env(x, n, l2, φ, albedo)

頂点 `(x, n)` から環境光への直接照明を NEE で推定する。
`2^l2` 個の z 層化サンプル (方位角 φ は共有) を使う。
一様半球サンプリングなので、推定量は (2ρ/n2) Σ E(ω) cosθ 1{可視}。
"""
function nee_env(x::Vec3, n::Vec3, l2::Int, φ::Float64, albedo::Float64)
    n2 = 1 << l2
    b1, b2 = onb(n)
    cφ = cos(φ)
    sφ = sin(φ)
    acc = 0.0
    for j in 0:(n2 - 1)
        z = (j + 0.5) / n2
        r = sqrt(max(1.0 - z * z, 0.0))
        w = (r * (cφ * b1[1] + sφ * b2[1]) + z * n[1],
             r * (cφ * b1[2] + sφ * b2[2]) + z * n[2],
             r * (cφ * b1[3] + sφ * b2[3]) + z * n[3])
        esc, _, _ = trace(x, w)
        if esc
            acc += env_radiance(w) * z
        end
    end
    return 2.0 * albedo * acc / n2
end

"""
    nee_env_hole(x, n, l2, φ, albedo, hole_radius, jitter=0.5)

開口の立体角への重点サンプリングによる NEE。円盤上を 2^l2 層化
(r² の層化、方位角 φ は共有) し、開口を見込む方向だけをサンプルする。
`jitter` を層内で一様に取れば不偏 (0.5 は中点で僅かにバイアス)。
"""
function nee_env_hole(x::Vec3, n::Vec3, l2::Int, φ::Float64, albedo::Float64,
                      hole_radius::Float64, jitter::Float64 = 0.5)
    n2 = 1 << l2
    cφ = cos(φ)
    sφ = sin(φ)
    acc = 0.0
    for j in 0:(n2 - 1)
        r = sqrt((j + jitter) / n2)
        p = (hole_radius * r * cφ, hole_radius * r * sφ, 1.0)
        to = (p[1] - x[1], p[2] - x[2], p[3] - x[3])
        dist = sqrt(dot3(to, to))
        d = (to[1] / dist, to[2] / dist, to[3] / dist)
        cos_s = dot3(d, n)
        cos_s <= 0.0 && continue
        d[3] <= 0.0 && continue
        pdf = 1.0 / (π * hole_radius^2) * dist^2 / d[3]
        esc, _, _ = trace(x, d)
        esc && (acc += env_radiance(d) * cos_s / pdf)
    end
    return albedo / π * acc / n2
end

"""
    nee_env_glass(x, n, l2, φ, albedo, hole_radius)

半球層化サンプリングのまま、可視判定を開口 (円盤) に揃えた NEE。
`nee_env_hole` と同じ積分を推定するので、同一ターゲットの比較に使える。
"""
function nee_env_glass(x::Vec3, n::Vec3, l2::Int, φ::Float64, albedo::Float64,
                       hole_radius::Float64)
    n2 = 1 << l2
    b1, b2 = onb(n)
    cφ = cos(φ)
    sφ = sin(φ)
    acc = 0.0
    for j in 0:(n2 - 1)
        z = (j + 0.5) / n2
        r = sqrt(max(1.0 - z * z, 0.0))
        w = (r * (cφ * b1[1] + sφ * b2[1]) + z * n[1],
             r * (cφ * b1[2] + sφ * b2[2]) + z * n[2],
             r * (cφ * b1[3] + sφ * b2[3]) + z * n[3])
        w[3] <= 0.0 && continue
        # 上面 z=1 に壁より先に着き、かつ開口内か
        tt = (1.0 - x[3]) / w[3]
        tw, _ = trace_wall(x, w)
        tt > tw && continue
        px = x[1] + tt * w[1]
        py = x[2] + tt * w[2]
        (px * px + py * py > hole_radius^2) && continue
        acc += env_radiance(w) * z
    end
    return 2.0 * albedo * acc / n2
end

"""
    mimc_delta(scene, rng, l1, l2)

混合差分 Δ_{l1,l2} を 1 サンプル計算する。
"""
function mimc_delta(scene::BoxScene, rng::AbstractRNG, l1::Int, l2::Int)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return 0.0 # カメラは壁を見る前提
    w = 1.0
    for _ in 1:l1
        d = cosine_hemisphere(rng, n)
        w *= scene.albedo
        esc, x, n = trace(x, d)
        esc && return 0.0
    end
    φ = 2π * rand(rng)
    fine = nee_env(x, n, l2, φ, scene.albedo)
    coarse = l2 > 0 ? nee_env(x, n, l2 - 1, φ, scene.albedo) : 0.0
    return w * (fine - coarse)
end

"""
    plain_nee_sample(scene, rng, L1, L2)

単一レベルの推定値 P_{L1,L2} を 1 サンプル計算する (MIMC との検証用)。
"""
function plain_nee_sample(scene::BoxScene, rng::AbstractRNG, L1::Int, L2::Int)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return 0.0
    acc = 0.0
    w = 1.0
    for _ in 0:L1
        φ = 2π * rand(rng)
        acc += w * nee_env(x, n, L2, φ, scene.albedo)
        d = cosine_hemisphere(rng, n)
        w *= scene.albedo
        esc, x, n = trace(x, d)
        esc && break
    end
    return acc
end

"""
    mimc_run(f, L1, L2; eps, pilot=200)

2 指数の MIMC。`f(l1, l2)` は混合差分 Δ_{l1,l2} のサンプラー。
パイロット実行で V と C を推定し、M_l = 2 ε^{-2} √(V_l/C_l) Σ √(V_k C_k) で割り当てる。
"""
function mimc_run(f::Function, L1::Int, L2::Int; eps::Float64, pilot::Int = 200)
    V = zeros(L1 + 1, L2 + 1)
    C = zeros(L1 + 1, L2 + 1)
    for l1 in 0:L1, l2 in 0:L2
        _, v = level_stats(() -> f(l1, l2), pilot)
        V[l1 + 1, l2 + 1] = v
        C[l1 + 1, l2 + 1] = (l1 + 1) * (1 << l2)
    end
    S = sum(sqrt.(V .* C))
    M = zeros(Int, L1 + 1, L2 + 1)
    for l1 in 0:L1, l2 in 0:L2
        M[l1 + 1, l2 + 1] =
            max(1, ceil(Int, 2 / eps^2 * sqrt(V[l1 + 1, l2 + 1] / C[l1 + 1, l2 + 1]) * S))
    end
    est = 0.0
    var = 0.0
    for l1 in 0:L1, l2 in 0:L2
        m, _ = level_stats(() -> f(l1, l2), M[l1 + 1, l2 + 1])
        est += m
        var += V[l1 + 1, l2 + 1] / M[l1 + 1, l2 + 1]
    end
    return (estimate = est, rmse = sqrt(var), V = V, M = M, C = C,
            cost = sum(M .* C))
end

"""
    coupled_path_values(scene, rng, L1, L2)

1 本のパスを L1 まで追跡し、(P_{L1,L2}, Δ 行列) を返す。
Δ 行列の `[b+1, l2+1]` が Δ_{b,l2}。すべて同じパスを共有するので、
集合 I に対する尾 `P - Σ_{i∈I} Δ_i` は低分散になる。
"""
function coupled_path_values(scene::BoxScene, rng::AbstractRNG, L1::Int, L2::Int)
    D = zeros(L1 + 1, L2 + 1)
    ok, x, n = trace(scene.camera, scene.dir)
    if ok
        D[1, 1] = scene.env
        return (scene.env, D)
    end
    w = 1.0
    P = 0.0
    for b in 0:L1
        φ = 2π * rand(rng)
        prev = 0.0
        for l2 in 0:L2
            ne = nee_env(x, n, l2, φ, scene.albedo)
            D[b + 1, l2 + 1] = w * (ne - prev)
            prev = ne
        end
        P += w * prev
        d = cosine_hemisphere(rng, n)
        w *= scene.albedo
        esc, x, n = trace(x, d)
        esc && break
    end
    return (P, D)
end

"""
    mimc_grow(scene, rng, L1, L2; eps, n=500, theta=0.5, se_max=Inf)

尾のバイアス |E[P] - Σ_I E[Δ_i]| を同一パス共有の差分で集約推定し、
|尾の平均| ≤ max(θ ε, 2 se) かつ se ≤ se_max になるまで前線のインデックスを
貪欲に成長させる。`se_max = ε/4` とすると尾の分散も認証できる。
"""
function mimc_grow(scene::BoxScene, rng::AbstractRNG, L1::Int, L2::Int;
                   eps::Float64, n::Int = 500, theta::Float64 = 0.5,
                   se_max::Float64 = Inf)
    P = Vector{Float64}(undef, n)
    D = Array{Float64}(undef, L1 + 1, L2 + 1, n)
    for k in 1:n
        p, d = coupled_path_values(scene, rng, L1, L2)
        P[k] = p
        D[:, :, k] = d
    end

    keep = falses(L1 + 1, L2 + 1)
    keep[1, 1] = true
    tail = P .- D[1, 1, :]

    while true
        mt = sum(tail) / n
        st = sqrt(var(tail) / n)
        abs(mt) <= max(theta * eps, 2 * st) && st <= se_max && break

        best = nothing
        best_abs = -1.0
        for l1 in 0:L1, l2 in 0:L2
            keep[l1 + 1, l2 + 1] && continue
            frontier = (l1 == 0 || keep[l1, l2 + 1]) && (l2 == 0 || keep[l1 + 1, l2])
            frontier || continue
            m = sum(D[l1 + 1, l2 + 1, :]) / n
            if abs(m) > best_abs
                best_abs = abs(m)
                best = (l1, l2)
            end
        end
        best === nothing && break
        keep[best[1] + 1, best[2] + 1] = true
        tail .-= D[best[1] + 1, best[2] + 1, :]
    end

    mt = sum(tail) / n
    st = sqrt(var(tail) / n)
    return (keep = keep, tail_mean = mt, tail_se = st)
end

"""
    mimc_fixed_set(f, keep; eps, pilot=200)

与えられたインデックス集合 `keep` 上で最適割当と MIMC 推定を行う。
"""
function mimc_fixed_set(f::Function, keep::AbstractMatrix{Bool}; eps::Float64,
                        pilot::Int = 200)
    L1, L2 = size(keep) .- 1
    V = zeros(L1 + 1, L2 + 1)
    C = zeros(L1 + 1, L2 + 1)
    for l1 in 0:L1, l2 in 0:L2
        keep[l1 + 1, l2 + 1] || continue
        _, v = level_stats(() -> f(l1, l2), pilot)
        V[l1 + 1, l2 + 1] = v
        C[l1 + 1, l2 + 1] = (l1 + 1) * (1 << l2)
    end
    S = sum(sqrt.(V[keep] .* C[keep]))
    M = zeros(Int, L1 + 1, L2 + 1)
    for idx in eachindex(keep)
        keep[idx] || continue
        M[idx] = max(1, ceil(Int, 2 / eps^2 * sqrt(V[idx] / C[idx]) * S))
    end
    est = 0.0
    var = 0.0
    for l1 in 0:L1, l2 in 0:L2
        keep[l1 + 1, l2 + 1] || continue
        m, _ = level_stats(() -> f(l1, l2), M[l1 + 1, l2 + 1])
        est += m
        var += V[l1 + 1, l2 + 1] / M[l1 + 1, l2 + 1]
    end
    return (estimate = est, rmse = sqrt(var), V = V, M = M, C = C,
            cost = sum(M .* C), S = S)
end

"""
    mimc_adaptive(f, L1max, L2max; eps, pilot=200, theta=0.1)

境界の平均が無視できなくなるまでインデックス集合を貪欲に成長させる MIMC。
前線の候補のうち |E[Δ_i]| が最大のものを |E[Δ_i]| ≥ θ ε である限り追加する
(バイアス制御)。割り当ては分散の最適式 M_i = 2 ε^{-2} √(V_i/C_i) S を使う。

注意: 分散 s_i = √(V_i C_i) だけで刈り込むと、E[Δ_i] が大きいままの要素を
落として推定値が大きく偏る (experiments のログ参照)。
"""
function mimc_adaptive(f::Function, L1max::Int, L2max::Int; eps::Float64,
                       pilot::Int = 200, theta::Float64 = 0.1)
    V = fill(NaN, L1max + 1, L2max + 1)
    MEAN = fill(NaN, L1max + 1, L2max + 1)
    keep = falses(L1max + 1, L2max + 1)
    keep[1, 1] = true
    m, v = level_stats(() -> f(0, 0), pilot)
    MEAN[1, 1] = m
    V[1, 1] = v

    while true
        best = nothing
        best_abs = -1.0
        for l1 in 0:L1max, l2 in 0:L2max
            keep[l1 + 1, l2 + 1] && continue
            frontier = (l1 == 0 || keep[l1, l2 + 1]) && (l2 == 0 || keep[l1 + 1, l2])
            frontier || continue
            if isnan(MEAN[l1 + 1, l2 + 1])
                m, v = level_stats(() -> f(l1, l2), pilot)
                MEAN[l1 + 1, l2 + 1] = m
                V[l1 + 1, l2 + 1] = v
            end
            if abs(MEAN[l1 + 1, l2 + 1]) > best_abs
                best_abs = abs(MEAN[l1 + 1, l2 + 1])
                best = (l1, l2)
            end
        end
        (best === nothing || best_abs < theta * eps) && break
        keep[best[1] + 1, best[2] + 1] = true
    end

    C = [(l1 + 1) * (1 << l2) for l1 in 0:L1max, l2 in 0:L2max]
    S = sum(sqrt.(V[keep] .* C[keep]))
    M = zeros(Int, L1max + 1, L2max + 1)
    for idx in eachindex(keep)
        keep[idx] || continue
        M[idx] = max(1, ceil(Int, 2 / eps^2 * sqrt(V[idx] / C[idx]) * S))
    end

    est = 0.0
    var = 0.0
    for l1 in 0:L1max, l2 in 0:L2max
        keep[l1 + 1, l2 + 1] || continue
        m, _ = level_stats(() -> f(l1, l2), M[l1 + 1, l2 + 1])
        est += m
        var += V[l1 + 1, l2 + 1] / M[l1 + 1, l2 + 1]
    end
    return (estimate = est, rmse = sqrt(var), V = V, M = M, C = C, keep = keep,
            cost = sum(M .* C), S = S)
end

"""
    mimc_delta_window(scene, rng, l1, l2; lo=0.10, hi=1.0, scale=false)

重み窓付きの MIMC 混合差分 Δ_{l1,l2} (BoxScene、窓のみを変える)。
`scale = true` なら窓をバウンスごとに albedo^b でスケールする
(インデックス依存の窓)。戻り値は (値, セグメント数)。
"""
function mimc_delta_window(scene::BoxScene, rng::AbstractRNG, l1::Int, l2::Int;
                           lo::Float64 = 0.10, hi::Float64 = 0.50,
                           scale::Bool = false)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return (0.0, 1)
    lows = [lo * (scale ? scene.albedo^b : 1.0) for b in 0:max(l1 - 1, 0)]
    highs = [hi * (scale ? scene.albedo^b : 1.0) for b in 0:max(l1 - 1, 0)]
    total = 0.0
    segments = 0
    stack = Tuple{Vec3, Vec3, Float64, Int}[(x, n, 1.0, 0)]
    while !isempty(stack)
        (x, n, w, b) = pop!(stack)
        if b == l1
            φ = 2π * rand(rng)
            fine = nee_env(x, n, l2, φ, scene.albedo)
            coarse = l2 > 0 ? nee_env(x, n, l2 - 1, φ, scene.albedo) : 0.0
            total += w * (fine - coarse)
            continue
        end
        d = cosine_hemisphere(rng, n)
        segments += 1
        esc, x2, n2 = trace(x, d)
        esc && continue

        wnext = w * scene.albedo
        lob = lows[min(b + 1, length(lows))]
        hib = highs[min(b + 1, length(highs))]
        if wnext < lob
            rand(rng) * lob > wnext && continue
            wnext = lob
        end
        if wnext > hib
            k = max(2, ceil(Int, wnext / hib))
            wnext /= k
            for _ in 1:k
                push!(stack, (x2, n2, wnext, b + 1))
            end
        else
            push!(stack, (x2, n2, wnext, b + 1))
        end
    end
    return (total, segments)
end

"""
    mimc_path_values(scene, rng, L1, L2; lo=0.10, hi=0.50, scale=false)

1 本のパスを L1 まで追跡し、全インデックス (l1, l2) の混合差分 Δ を返す
(サイズ (L1+1) × (L2+1)、窓付き)。各頂点で NEE の全レベルを評価するので、
レベルごとに独立に走らせるより大幅に安い。
"""
function mimc_path_values(scene::BoxScene, rng::AbstractRNG, L1::Int, L2::Int;
                          lo::Float64 = 0.10, hi::Float64 = 0.50,
                          scale::Bool = false)
    out = zeros(L1 + 1, L2 + 1)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return out
    lows = [lo * (scale ? scene.albedo^b : 1.0) for b in 0:max(L1 - 1, 0)]
    highs = [hi * (scale ? scene.albedo^b : 1.0) for b in 0:max(L1 - 1, 0)]
    stack = Tuple{Vec3, Vec3, Float64, Int}[(x, n, 1.0, 0)]
    while !isempty(stack)
        (x, n, w, b) = pop!(stack)
        φ = 2π * rand(rng)
        prev = 0.0
        for l2 in 0:L2
            ne = nee_env(x, n, l2, φ, scene.albedo)
            out[b + 1, l2 + 1] += w * (ne - prev)
            prev = ne
        end
        b == L1 && continue

        d = cosine_hemisphere(rng, n)
        wnext = w * scene.albedo
        esc, x2, n2 = trace(x, d)
        esc && continue

        lob = lows[min(b + 1, length(lows))]
        hib = highs[min(b + 1, length(highs))]
        if wnext < lob
            rand(rng) * lob > wnext && continue
            wnext = lob
        end
        if wnext > hib
            k = max(2, ceil(Int, wnext / hib))
            wnext /= k
            for _ in 1:k
                push!(stack, (x2, n2, wnext, b + 1))
            end
        else
            push!(stack, (x2, n2, wnext, b + 1))
        end
    end
    return out
end

"""
    mimc_run_windowed(scene, rng, L1, L2; eps, pilot=200, lo=0.10, hi=1.0, scale=false)

窓付き差分サンプラーで V_i と実測コスト C_i を推定し、最適割当で MIMC を実行する。
"""
function mimc_run_windowed(scene::BoxScene, rng::AbstractRNG, L1::Int, L2::Int;
                           eps::Float64, pilot::Int = 200, lo::Float64 = 0.10,
                           hi::Float64 = 0.50, scale::Bool = false)
    V = zeros(L1 + 1, L2 + 1)
    C = zeros(L1 + 1, L2 + 1)
    for l1 in 0:L1, l2 in 0:L2
        s = 0.0
        s2 = 0.0
        c = 0.0
        for _ in 1:pilot
            v, seg = mimc_delta_window(scene, rng, l1, l2; lo = lo, hi = hi,
                                      scale = scale)
            s += v
            s2 += v * v
            c += seg
        end
        m = s / pilot
        V[l1 + 1, l2 + 1] = max((s2 / pilot - m * m) * pilot / (pilot - 1), 0.0)
        C[l1 + 1, l2 + 1] = max(c / pilot, 1.0)
    end
    S = sum(sqrt.(V .* C))
    M = zeros(Int, L1 + 1, L2 + 1)
    for idx in eachindex(V)
        M[idx] = max(1, ceil(Int, 2 / eps^2 * sqrt(V[idx] / C[idx]) * S))
    end
    est = 0.0
    var = 0.0
    for l1 in 0:L1, l2 in 0:L2
        m, _ = level_stats(() -> mimc_delta_window(scene, rng, l1, l2; lo = lo,
                                                  hi = hi, scale = scale)[1],
                           M[l1 + 1, l2 + 1])
        est += m
        var += V[l1 + 1, l2 + 1] / M[l1 + 1, l2 + 1]
    end
    return (estimate = est, rmse = sqrt(var), V = V, M = M, C = C,
            cost = sum(M .* C), S = S)
end
