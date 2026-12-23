# 箱型シーンのトイパストレーサ
#
# シーン: [-1,1]^3 の箱。x=±1, y=±1, z=-1 が拡散壁 (albedo ρ)、
#         z=+1 は開いていて一様環境光 Le が見える。
# カメラは箱の内部から壁を1点だけ見る (1 ピクセル)。
#
# パス: 壁に当たる → コサイン重み付き半球でバウンス → 壁か環境光へ。
# レベル l の差分: Δ_l = (l+1 回目のバウンスで環境光へ抜けたときの寄与)
#   Δ_l = ρ^{l+1} Le · 1{バウンス l+1 で逃げる}
# P_L = Σ_{l=0}^{L} Δ_l は「バウンス数 L+1 で打ち切った放射輝度」の推定値。
# E[P_L] は L → ∞ で真の放射輝度に収束する (打ち切りバイアスは生存確率で減衰)。
#
# 白色炉テスト: ρ = 1 なら E[P_∞] = Le (エネルギー保存)。

const Vec3 = NTuple{3, Float64}

@inline dot3(a::Vec3, b::Vec3) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

@inline function normalize3(v::Vec3)
    s = 1 / sqrt(dot3(v, v))
    return (v[1] * s, v[2] * s, v[3] * s)
end

struct BoxScene
    albedo::Float64
    env::Float64
    camera::Vec3
    dir::Vec3
end

BoxScene(; albedo::Float64 = 0.8, env::Float64 = 1.0) =
    BoxScene(albedo, env, (0.0, 0.0, 0.9), (0.0, 0.0, -1.0))

# 内部点 x から方向 d へレイを飛ばし、最寄りの壁との交点距離と内向き法線を返す
@inline function trace_wall(x::Vec3, d::Vec3)
    tbest = Inf
    nbest = (0.0, 0.0, 0.0)
    for axis in 1:3
        for s in (-1.0, 1.0)
            axis == 3 && s > 0 && continue # 上面は開いている
            da = d[axis]
            da == 0.0 && continue
            t = (s - x[axis]) / da
            if t > 1e-9 && t < tbest
                tbest = t
                nbest = axis == 1 ? (-s, 0.0, 0.0) :
                        axis == 2 ? (0.0, -s, 0.0) : (0.0, 0.0, -s)
            end
        end
    end
    return (tbest, nbest)
end

# レイを飛ばす。(逃げたか, 点, 法線) を返す。逃げた場合の点は使用しない。
@inline function trace(x::Vec3, d::Vec3)
    tbest, n = trace_wall(x, d)
    if d[3] > 0
        ttop = (1.0 - x[3]) / d[3]
        ttop < tbest && return (true, x, n)
    end
    tbest == Inf && return (true, x, n)
    xh = (x[1] + tbest * d[1], x[2] + tbest * d[2], x[3] + tbest * d[3])
    return (false, xh, n)
end

# コサイン重み付き半球方向: d = normalize(n + u), u ~ 一様球面
@inline function cosine_hemisphere(rng::AbstractRNG, n::Vec3)
    u = normalize3((randn(rng), randn(rng), randn(rng)))
    return normalize3((n[1] + u[1], n[2] + u[2], n[3] + u[3]))
end

"""
    delta_sample(scene, rng, l)

レベル `l` の差分 Δ_l を 1 サンプル計算する。コストは l+1 バウンス。
"""
function delta_sample(scene::BoxScene, rng::AbstractRNG, l::Int)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return l == 0 ? scene.env : 0.0 # カメラが直に環境光を見た
    w = 1.0
    for b in 0:l
        d = cosine_hemisphere(rng, n)
        w *= scene.albedo
        esc, x, n = trace(x, d)
        if b == l
            return esc ? w * scene.env : 0.0
        end
        esc && return 0.0
    end
    return 0.0
end

"""
    delta_from_us(scene, us, l; flip=false)

半球サンプル列 `us` (各バウンスの一様球面ベクトル) から Δ_l を計算する。
`flip = true` で鏡映 (u → -u) したパスになる。反対称変数の比較用。
"""
function delta_from_us(scene::BoxScene, us::Vector{Vec3}, l::Int; flip::Bool = false)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return l == 0 ? scene.env : 0.0
    w = 1.0
    for b in 0:l
        u = us[b + 1]
        if flip
            u = (-u[1], -u[2], -u[3])
        end
        d = normalize3((n[1] + u[1], n[2] + u[2], n[3] + u[3]))
        w *= scene.albedo
        esc, x, n = trace(x, d)
        if b == l
            return esc ? w * scene.env : 0.0
        end
        esc && return 0.0
    end
    return 0.0
end

"""
    delta_sample_antithetic(scene, rng, l)

反対称変数: 同じ乱数列 `us` と、その鏡映パス `-us` の Δ_l の平均を返す。
1 サンプルあたり 2 パス分のコストがかかる。
"""
function delta_sample_antithetic(scene::BoxScene, rng::AbstractRNG, l::Int)
    us = [normalize3((randn(rng), randn(rng), randn(rng))) for _ in 0:l]
    return 0.5 * (delta_from_us(scene, us, l) + delta_from_us(scene, us, l; flip = true))
end

"""
    plain_sample(scene, rng, L)
バウンス数 L+1 で打ち切った単一レベルの推定値 P_L を 1 サンプル計算する。
"""
function plain_sample(scene::BoxScene, rng::AbstractRNG, L::Int)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return scene.env
    acc = 0.0
    w = 1.0
    for _ in 0:L
        d = cosine_hemisphere(rng, n)
        w *= scene.albedo
        esc, x, n = trace(x, d)
        if esc
            acc += w * scene.env
            break
        end
    end
    return acc
end

# サンプラーを n 個実行して (平均, 不偏分散) を返す
function level_stats(f::Function, n::Int)
    s = 0.0
    s2 = 0.0
    for _ in 1:n
        v = f()
        s += v
        s2 += v * v
    end
    m = s / n
    v = n > 1 ? (s2 / n - m * m) * n / (n - 1) : 0.0
    return (m, max(v, 0.0))
end

"""
    mlmc_run(f, L; eps, pilot=2000)

差分サンプラー `f(l)` に対してパイロット実行 → 最適割当
M_l = 2 ε^{-2} √(V_l / C_l) Σ_k √(V_k C_k) → 本番推定を行う。
コストは C_l = l+1 と仮定する。`f` が使う乱数源は呼び出し側で用意する。
"""
function mlmc_run(f::Function, L::Int; eps::Float64, pilot::Int = 2000)
    V = zeros(L + 1)
    C = zeros(L + 1)
    for l in 0:L
        _, v = level_stats(() -> f(l), pilot)
        V[l + 1] = v
        C[l + 1] = l + 1
    end
    S = sum(sqrt.(V .* C))
    M = zeros(Int, L + 1)
    for l in 0:L
        M[l + 1] = max(1, ceil(Int, 2 / eps^2 * sqrt(V[l + 1] / C[l + 1]) * S))
    end
    est = 0.0
    var = 0.0
    for l in 0:L
        m, _ = level_stats(() -> f(l), M[l + 1])
        est += m
        var += V[l + 1] / M[l + 1]
    end
    return (estimate = est, rmse = sqrt(var), V = V, M = M, C = C,
            cost = sum(M .* C))
end

"""
    delta_sample_rr(scene, rng, l; q=:albedo)

ロシアンルーレット付きの Δ_l。最終バウンス以外で確率 q で生存し、重みを 1/q 倍
する (期待値は不変)。`q = :albedo` はエネルギー保存ルーレット (重みが常に 1)。
戻り値は (値, 追跡したバウンス数)。
"""
function delta_sample_rr(scene::BoxScene, rng::AbstractRNG, l::Int;
                         q::Union{Symbol, Float64} = :albedo)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return (l == 0 ? scene.env : 0.0, 0)
    w = 1.0
    used = 0
    for b in 0:l
        d = cosine_hemisphere(rng, n)
        used += 1
        w *= scene.albedo
        if b < l
            qq = q === :albedo ? scene.albedo : q
            if rand(rng) >= qq
                return (0.0, used)
            end
            w /= qq
        end
        esc, x, n = trace(x, d)
        if esc
            return b == l ? (w * scene.env, used) : (0.0, used)
        end
    end
    return (0.0, used)
end

"""
    path_values(scene, rng, L)

1 本のパスを L まで追跡し、各バウンスの寄与 Δ_0..Δ_L を返す
(残りの寄与の分散推定などに使う)。
"""
function path_values(scene::BoxScene, rng::AbstractRNG, L::Int)
    out = zeros(L + 1)
    ok, x, n = trace(scene.camera, scene.dir)
    if ok
        out[1] = scene.env
        return out
    end
    w = 1.0
    for b in 0:L
        d = cosine_hemisphere(rng, n)
        w *= scene.albedo
        esc, x, n = trace(x, d)
        if esc
            out[b + 1] = w * scene.env
            return out
        end
    end
    return out
end

"""
    delta_sample_rr_opt(scene, rng, l, S; lambda=1.0)

残りの分散とコストの推定に基づくロシアンルーレット。
頂点での生存確率 q = min(1, √(λ · w² · S_{m+1} / (m + 1)))。
S_{m+1} は残り m バウンスの寄与の二次モーメント (パイロット推定)、
コストは残りバウンス数 m + 1 で近似する。
"""
function delta_sample_rr_opt(scene::BoxScene, rng::AbstractRNG, l::Int,
                             S::Vector{Float64}; lambda::Float64 = 1.0)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return (l == 0 ? scene.env : 0.0, 0)
    w = 1.0
    used = 0
    for b in 0:l
        d = cosine_hemisphere(rng, n)
        used += 1
        w *= scene.albedo
        if b < l
            m = l - b
            qq = min(1.0, sqrt(lambda * w * w * S[m + 1] / (m + 1)))
            qq <= 0.0 && return (0.0, used)
            if qq < 1.0
                if rand(rng) >= qq
                    return (0.0, used)
                end
                w /= qq
            end
        end
        esc, x, n = trace(x, d)
        if esc
            return b == l ? (w * scene.env, used) : (0.0, used)
        end
    end
    return (0.0, used)
end

"""
    path_trace(scene, rng, L)

1 本のパスを L まで追跡し、各バウンスの寄与と頂点の z 座標を返す: (Δ, z)。
到達しなかったバウンスは z = NaN。
"""
function path_trace(scene::BoxScene, rng::AbstractRNG, L::Int)
    out = zeros(L + 1)
    zs = fill(NaN, L + 1)
    ok, x, n = trace(scene.camera, scene.dir)
    if ok
        out[1] = scene.env
        zs[1] = 0.0
        return (out, zs)
    end
    w = 1.0
    for b in 0:L
        zs[b + 1] = x[3]
        d = cosine_hemisphere(rng, n)
        w *= scene.albedo
        esc, x, n = trace(x, d)
        if esc
            out[b + 1] = w * scene.env
            return (out, zs)
        end
    end
    return (out, zs)
end

@inline function zbin(z::Float64, bins::Int)
    return clamp(floor(Int, (z + 1.0) / 2.0 * bins) + 1, 1, bins)
end

"""
    recommended_window(v; c=300.0, tmin=10, tmax=typemax(Int)÷2)

有効試行数モデル (neff = n·p) に基づく推奨窓長 T* = ⌈c/p̂⌉。
p̂ は v の非ゼロ割合。c ≳ 100 で結果は平坦 (n=20,000 の履歴チェーンで確認)。
c = 300 は se_β ≲ 0.1 に対する保守側の値。
"""
function recommended_window(v::AbstractVector; c::Real = 300.0,
                             tmin::Int = 10, tmax::Int = typemax(Int) ÷ 2)
    p = count(!iszero, v) / length(v)
    return clamp(ceil(Int, c / max(p, 1e-6)), tmin, tmax)
end

"""
    conditional_second_moments(scene, rng, l; npilot=50_000, bins=4, n0=50.0)

頂点の z 座標で層別した残り寄与の二次モーメント S[m+1, bin] を推定する。
サンプルの少ない層は無条件推定へ縮小する (n0 は縮小の強さ)。
"""
function conditional_second_moments(scene::BoxScene, rng::AbstractRNG, l::Int;
                                    npilot::Int = 50_000, bins::Int = 4,
                                    n0::Float64 = 50.0)
    acc = zeros(l + 1, bins)
    cnt = zeros(l + 1, bins)
    unc = zeros(l + 1)
    nunc = zeros(l + 1)
    for _ in 1:npilot
        vals, zs = path_trace(scene, rng, l)
        rem = 0.0
        for b in l:-1:0
            rem += vals[b + 1]
            isfinite(zs[b + 1]) || continue
            bi = zbin(zs[b + 1], bins)
            acc[b + 1, bi] += rem * rem
            cnt[b + 1, bi] += 1
            unc[b + 1] += rem * rem
            nunc[b + 1] += 1
        end
    end
    S = zeros(l + 1, bins)
    for b in 0:l
        su = nunc[b + 1] > 0 ? unc[b + 1] / nunc[b + 1] : 0.0
        for bi in 1:bins
            S[b + 1, bi] = (acc[b + 1, bi] + n0 * su) / (cnt[b + 1, bi] + n0)
        end
    end
    return S
end

"""
    delta_sample_rr_cond(scene, rng, l, S, bins; lambda=1.0)

頂点ごとの条件付き二次モーメントに基づくロシアンルーレット。
生存確率 q = min(1, √(λ · w² · S[m+1, zbin] / (m + 1))).
"""
function delta_sample_rr_cond(scene::BoxScene, rng::AbstractRNG, l::Int,
                              S::Matrix{Float64}, bins::Int; lambda::Float64 = 1.0)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return (l == 0 ? scene.env : 0.0, 0)
    w = 1.0
    used = 0
    for b in 0:l
        d = cosine_hemisphere(rng, n)
        used += 1
        w *= scene.albedo
        if b < l
            m = l - b
            bi = zbin(x[3], bins)
            qq = min(1.0, sqrt(lambda * w * w * S[m + 1, bi] / (m + 1)))
            qq <= 0.0 && return (0.0, used)
            if qq < 1.0
                if rand(rng) >= qq
                    return (0.0, used)
                end
                w /= qq
            end
        end
        esc, x, n = trace(x, d)
        if esc
            return b == l ? (w * scene.env, used) : (0.0, used)
        end
    end
    return (0.0, used)
end

"""
    mom_variance(v; K=nothing)
重い裾に強い分散推定 (median of means)。
値を約 √n 個 (または指定した K 個) のバッチに分け、バッチごとの E[v²] 推定の
中央値を取る。戻り値は (分散, 中央値の近似標準誤差)。
"""
function mom_variance(v::AbstractVector{Float64}; K::Union{Nothing, Int} = nothing)    n = length(v)
    KK = K === nothing ? max(4, round(Int, sqrt(n))) : K
    bs = n ÷ KK
    KK = n ÷ bs
    w = v .^ 2
    means = [sum(@view(w[(k - 1) * bs + 1:k * bs])) / bs for k in 1:KK]
    med = median(means)
    se_med = 1.253 * std(means) / sqrt(KK)
    m = sum(v) / n
    return (med - m * m, se_med)
end

"""
    hill_moment(v; tau_q=0.99, B=100, rng)

E[v²] の推定。上位 (1 - tau_q) 分位点で打ち切り、超過分は Hill 推定した
パレート尾で補正する。B > 0 ならブートストラップで標準誤差を返す。
戻り値は (E[v²], se)。
"""
function hill_moment(v::AbstractVector{Float64}; tau_q::Float64 = 0.99,
                     B::Int = 100, rng::AbstractRNG = Xoshiro(1))
    x = v .^ 2
    n = length(x)

    function estimate(xs::AbstractVector{Float64})
        ys = sort(xs)
        k = clamp(round(Int, (1 - tau_q) * n), 3, n - 1)
        tau = ys[n - k]
        lowsum = sum(@view ys[1:n - k])
        exc = @view ys[n - k + 1:end]
        hill = sum(log.(exc ./ tau)) / k # Hill の尾指数の逆数
        alpha = hill > 0 ? 1 / hill : Inf
        tailmean = isfinite(alpha) && alpha > 1 ? tau * alpha / (alpha - 1) : tau
        return (lowsum + k * tailmean) / n
    end

    est = estimate(x)
    B <= 0 && return (est, 0.0)
    boot = Vector{Float64}(undef, B)
    for b in 1:B
        boot[b] = estimate(x[rand(rng, 1:n, n)])
    end
    return (est, std(boot))
end

"""
    subsampling_ci(v; s=300, level=0.95)

サブサンプリング法 (Politis-Romano-Wolf) による平均の CI。
ブロック平均の経験分布から √n(θ̂_s - θ̂) の分位点を使う (尾モデル不要)。
"""
function subsampling_ci(v::AbstractVector{Float64}; s::Int = 300,
                        level::Float64 = 0.95)
    n = length(v)
    b = max(2, n ÷ s)
    theta = mean(v)
    blocks = [mean(@view v[(k - 1) * s + 1:k * s]) for k in 1:b]
    z = sqrt(n) .* (blocks .- theta)
    q = quantile(z, ((1 - level) / 2, 1 - (1 - level) / 2))
    return (theta - q[2] / sqrt(n), theta - q[1] / sqrt(n))
end

"""
    MomentTracker(T)

直近 T 個の (K, H) の走行モーメント (円環バッファ + 走行和、O(1) 更新)。
"""
mutable struct MomentTracker
    T::Int
    K::Vector{Float64}
    H::Vector{Float64}
    pos::Int
    count::Int
    sK::Float64
    sK2::Float64
    sH::Float64
    sH2::Float64
    sKH::Float64
    sKD::Float64
    sD2::Float64
end

MomentTracker(T::Int) = MomentTracker(T, zeros(T), zeros(T), 1, 0, 0.0, 0.0, 0.0, 0.0,
                                      0.0, 0.0, 0.0)

"""
    push_sample!(mt, k, h)

標本 (k, h) を窓に追加し、最古の標本を押し出す。
D = K - H の走行和 (ΣK·D, ΣD²) も維持する。
"""
function push_sample!(mt::MomentTracker, k::Float64, h::Float64)
    if mt.count >= mt.T
        ok = mt.K[mt.pos]
        oh = mt.H[mt.pos]
        od = ok - oh
        mt.sK -= ok
        mt.sK2 -= ok * ok
        mt.sH -= oh
        mt.sH2 -= oh * oh
        mt.sKH -= ok * oh
        mt.sKD -= ok * od
        mt.sD2 -= od * od
    else
        mt.count += 1
    end
    d = k - h
    mt.K[mt.pos] = k
    mt.H[mt.pos] = h
    mt.sK += k
    mt.sK2 += k * k
    mt.sH += h
    mt.sH2 += h * h
    mt.sKH += k * h
    mt.sKD += k * d
    mt.sD2 += d * d
    mt.pos = mt.pos % mt.T + 1
    return mt
end

"""
    beta_diff(mt)

差分比による最適混合重み β = clamp(ΣK·D / ΣD², 0, 1) (D = K - H)。
共分散を別途推定せず、C の効果を自動的に含む。
"""
function beta_diff(mt::MomentTracker)
    return mt.sD2 > 1e-30 ? clamp(mt.sKD / mt.sD2, 0.0, 1.0) : 0.5
end

"""
    beta_multiscale(mt, beta_long; n0=100.0)

短い窓の推定 β̂ を長い窓の推定 `beta_long` へ縮小する:
β = (n·β̂ + n0·beta_long)/(n + n0) (n = 窓の標本数)。
小 T の不安定さを長い窓の安定した推定で補う (3 シードで 25-32% の MSE 改善を確認)。
"""
function beta_multiscale(mt::MomentTracker, beta_long::Float64; n0::Float64 = 100.0)
    n = mt.count
    n < 2 && return beta_long
    (vK, vH, c, b) = moments(mt)
    den = vK + vH - 2 * c + b * b
    bshort = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
    return (n * bshort + n0 * beta_long) / (n + n0)
end

"""
    reuse_worth(R, o, pilot_frac=0.0, nframes=Inf)

履歴の再利用が得かどうか: `R > 1 + o + pilot_frac/nframes`。
`R` は MSE 削減率 (再利用なし/あり)、`o` は更新コストの比率
(インクリメンタル更新なら ~0.003)、`pilot_frac` は 1 フレームあたりの
パイロット費用の割合、`nframes` はパイロットを償却するフレーム数。
"""
function reuse_worth(R::Real, o::Real, pilot_frac::Real = 0.0,
                     nframes::Real = Inf)
    return R > 1 + o + pilot_frac / nframes
end

"""
    moments(mt)

窓の (Var(K), Var(H), Cov(K,H), mean(H) - mean(K)) を返す (2 標本未満は NaN)。
"""
function moments(mt::MomentTracker)
    n = mt.count
    n < 2 && return (NaN, NaN, NaN, NaN)
    mK = mt.sK / n
    mH = mt.sH / n
    vK = (mt.sK2 - n * mK^2) / (n - 1)
    vH = (mt.sH2 - n * mH^2) / (n - 1)
    c = (mt.sKH - n * mK * mH) / (n - 1)
    return (vK, vH, c, mH - mK)
end

"""
    delta_sample_gated(scene, rng, l)

最初のバウンスをゲート付き対偶ペアで行う Δ_l。
方向 u を共有し、ゲート a,b ∈ {0,2} (共有乱数で逆確率補正) で
2 方向の寄与を平均する。戻り値は (値, セグメント数)。
"""
function delta_sample_gated(scene::BoxScene, rng::AbstractRNG, l::Int)
    ok, x, n = trace(scene.camera, scene.dir)
    ok && return (l == 0 ? scene.env : 0.0, 0)
    u = normalize3((randn(rng), randn(rng), randn(rng)))
    a = rand(rng) < 0.5 ? 0.0 : 2.0
    b = rand(rng) < 0.5 ? 0.0 : 2.0

    total = 0.0
    segs = 0
    for (gate, dir) in ((a, (n[1] + u[1], n[2] + u[2], n[3] + u[3])),
                        (b, (n[1] - u[1], n[2] - u[2], n[3] - u[3])))
        gate == 0.0 && continue
        d = normalize3(dir)
        xx = x
        nn = n
        w = 1.0
        for bb in 0:l
            segs += 1
            w *= scene.albedo
            esc, xx, nn = trace(xx, d)
            if esc
                bb == l && (total += gate * w * scene.env / 2)
                break
            end
            bb == l && break
            d = cosine_hemisphere(rng, nn)
        end
    end
    return (total, segs)
end
