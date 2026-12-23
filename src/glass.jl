# ガラス球のある箱型シーンとコースティクスのレアイベント推定
#
# シーン: 箱 (5面の拡散壁) + 内部にガラス球。上面 z=+1 は半径 hole_radius の
# 小さな開口だけで、そこから一様環境光 Le が見える。
# 推定器 (1 バウンス打ち切り):
#   カメラ → 床 → 拡散バウンス → (球に入れば屈折) → 開口から抜けたら Le。
# ガラス球はレンズとして働き、方向の写像が折り畳まれる = コースティクス構造。
# レアイベント: 「拡散バウンスが小さな開口に抜ける」は低確率・高寄与。
# 重点サンプリング: バウンス方向を混合分布
#   q = α q_aim + (1-α) q_cosine
# からサンプリングし、尤度比 q_cosine / q を重みに掛ける。
# q_aim は開口 (:hole)、球 (:sphere)、またはレンズを通して開口に届く方向の
# 集合 (CausticProposal) を狙う。
#
# 簡略化: フレネル反射は無視 (屈折のみ、全反射は鏡面反射)。

struct GlassScene
    albedo::Float64
    env::Float64
    camera::Vec3
    dir::Vec3
    center::Vec3
    radius::Float64
    ior::Float64
    hole_radius::Float64
end

GlassScene(; albedo::Float64 = 0.9, env::Float64 = 1.0,
           center::Vec3 = (0.45, 0.0, 0.2), radius::Float64 = 0.35,
           ior::Float64 = 1.5, hole_radius::Float64 = 0.12) =
    GlassScene(albedo, env, (0.0, 0.0, 0.9), (0.0, 0.0, -1.0), center, radius, ior,
               hole_radius)

# レイと球の交点 (点 o から d)。当たらなければ t = Inf。
@inline function sphere_hit(o::Vec3, d::Vec3, c::Vec3, r::Float64)
    oc = (o[1] - c[1], o[2] - c[2], o[3] - c[3])
    b = dot3(oc, d)
    cc = dot3(oc, oc) - r * r
    disc = b * b - cc
    disc <= 0 && return (Inf, (0.0, 0.0, 0.0))
    sq = sqrt(disc)
    t = -b - sq
    t <= 1e-6 && (t = -b + sq)
    t <= 1e-6 && return (Inf, (0.0, 0.0, 0.0))
    p = (o[1] + t * d[1], o[2] + t * d[2], o[3] + t * d[3])
    n = normalize3((p[1] - c[1], p[2] - c[2], p[3] - c[3]))
    return (t, n)
end

# 壁 or 球への最近ヒット。上面 z=+1 は半径 hole_radius の開口のみ環境光へ抜けられる。
# 戻り値: (逃げたか, 球に当たったか, 点, 法線)
@inline function trace_glass(scene::GlassScene, x::Vec3, d::Vec3)
    tw, nw = trace_wall(x, d)
    ts, ns = sphere_hit(x, d, scene.center, scene.radius)
    tbest = tw
    nbest = nw
    hs = false
    if ts < tw
        tbest = ts
        nbest = ns
        hs = true
    end
    if d[3] > 0
        ttop = (1.0 - x[3]) / d[3]
        if ttop < tbest
            px = x[1] + ttop * d[1]
            py = x[2] + ttop * d[2]
            if px * px + py * py <= scene.hole_radius^2
                return (true, false, x, nbest)
            end
            tbest = ttop
            nbest = (0.0, 0.0, -1.0)
            hs = false
        end
    end
    tbest == Inf && return (true, false, x, nbest)
    xh = (x[1] + tbest * d[1], x[2] + tbest * d[2], x[3] + tbest * d[3])
    return (false, hs, xh, nbest)
end

"""
    refract(d, n, eta)

屈折方向を返す。`n` は入射側を向く法線 (d と反対側)、`eta = n_入射 / n_屈折`。
全反射の場合は (反射方向, true) を返す。
"""
@inline function refract(d::Vec3, n::Vec3, eta::Float64)
    cosi = -dot3(n, d)
    sin2t = eta * eta * (1.0 - cosi * cosi)
    if sin2t > 1.0
        refl = (d[1] + 2 * cosi * n[1], d[2] + 2 * cosi * n[2], d[3] + 2 * cosi * n[3])
        return (refl, true)
    end
    cost = sqrt(1.0 - sin2t)
    t = (eta * d[1] + (eta * cosi - cost) * n[1],
         eta * d[2] + (eta * cosi - cost) * n[2],
         eta * d[3] + (eta * cosi - cost) * n[3])
    return (normalize3(t), false)
end

# x から d へレイを飛ばし、球を屈折で通って開口から抜けるか
function escapes_after_lens(scene::GlassScene, x::Vec3, d::Vec3)
    for _ in 1:16
        ok, hs, x, n = trace_glass(scene, x, d)
        ok && return true
        hs || return false
        entering = dot3(n, d) < 0
        nf = entering ? n : (-n[1], -n[2], -n[3])
        eta = entering ? 1.0 / scene.ior : scene.ior
        d, tir = refract(d, nf, eta)
    end
    return false
end

# 開口 (z=1 の半径 rh の円盤) を一様にサンプルしたときの立体角 pdf
@inline function hole_pdf(scene::GlassScene, x::Vec3, d::Vec3)
    d[3] <= 0 && return 0.0
    t = (1.0 - x[3]) / d[3]
    px = x[1] + t * d[1]
    py = x[2] + t * d[2]
    (px * px + py * py > scene.hole_radius^2) && return 0.0
    return 1.0 / (π * scene.hole_radius^2) * t * t / d[3]
end

# 方向 d の球面一様サンプリングの立体角 pdf (球に当たらなければ 0)
# 注意: 球面上の点は手前側にも奥側にも分布するので、両方の交点の寄与を足す。
@inline function spaced_pdf(scene::GlassScene, x::Vec3, d::Vec3)
    oc = (x[1] - scene.center[1], x[2] - scene.center[2], x[3] - scene.center[3])
    b = dot3(oc, d)
    cc = dot3(oc, oc) - scene.radius^2
    disc = b * b - cc
    disc <= 0 && return 0.0
    sq = sqrt(disc)
    total = 0.0
    for t in (-b - sq, -b + sq)
        t <= 1e-6 && continue
        p = (x[1] + t * d[1], x[2] + t * d[2], x[3] + t * d[3])
        np = normalize3((p[1] - scene.center[1], p[2] - scene.center[2],
                         p[3] - scene.center[3]))
        cosl = abs(dot3(np, d))
        cosl < 1e-12 && continue
        total += t * t / cosl
    end
    return total / (4 * π * scene.radius^2)
end

# --- レンズを通して開口に届く方向の提案分布 --------------------------------

struct CausticProposal
    scene::GlassScene
    x0::Vec3  # 床のヒット点
    axis::Vec3
    b1::Vec3
    b2::Vec3
    nth::Int
    nph::Int
    theta_max::Float64
    mask::BitMatrix
    sinw::Matrix{Float64}
    total::Float64
end

"""
    caustic_proposal(scene; nth=24, nph=48)

床点から球を見込む半球を (θ, φ) グリッドに切り、レンズ (球の屈折) を通した先が
開口に入るセルを列挙して提案分布を作る。
"""
function caustic_proposal(scene::GlassScene; nth::Int = 24, nph::Int = 48)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    (ok || hs) && error("カメラは壁を見る必要がある")
    axis = normalize3((x[1] - scene.center[1], x[2] - scene.center[2],
                       x[3] - scene.center[3]))
    b1, b2 = onb(axis)
    # 球が見えるキャップの限界 (これを超えると方向が別の交点に写像される)
    dist = sqrt(dot3((x[1] - scene.center[1], x[2] - scene.center[2],
                      x[3] - scene.center[3]),
                     (x[1] - scene.center[1], x[2] - scene.center[2],
                      x[3] - scene.center[3])))
    theta_max = acos(clamp(scene.radius / dist, -1.0, 1.0))
    mask = falses(nth, nph)
    sinw = zeros(nth, nph)
    total = 0.0
    dθ = theta_max / nth
    dφ = 2π / nph
    for i in 1:nth, j in 1:nph
        θ = (i - 0.5) * dθ
        φ = (j - 0.5) * dφ
        st = sin(θ)
        ct = cos(θ)
        u = (st * (cos(φ) * b1[1] + sin(φ) * b2[1]) + ct * axis[1],
             st * (cos(φ) * b1[2] + sin(φ) * b2[2]) + ct * axis[2],
             st * (cos(φ) * b1[3] + sin(φ) * b2[3]) + ct * axis[3])
        p = (scene.center[1] + scene.radius * u[1],
             scene.center[2] + scene.radius * u[2],
             scene.center[3] + scene.radius * u[3])
        d = normalize3((p[1] - x[1], p[2] - x[2], p[3] - x[3]))
        cos_surf = dot3(d, n)
        if cos_surf > 0.0 && escapes_after_lens(scene, x, d)
            mask[i, j] = true
            # 最適提案 q ∝ q_cos に近づけるためコサイン因子も重みに入れる
            sinw[i, j] = st * cos_surf
            total += sinw[i, j]
        end
    end
    return CausticProposal(scene, x, axis, b1, b2, nth, nph, theta_max, mask, sinw,
                           total)
end

# 提案分布からバウンス方向を 1 つサンプリング
function sample_caustic(q::CausticProposal, rng::AbstractRNG)
    r = rand(rng) * q.total
    acc = 0.0
    ci = 1
    cj = 1
    for i in 1:q.nth, j in 1:q.nph
        q.mask[i, j] || continue
        acc += q.sinw[i, j]
        if acc >= r
            ci = i
            cj = j
            break
        end
    end
    dθ = q.theta_max / q.nth
    dφ = 2π / q.nph
    θ = (ci - 1 + rand(rng)) * dθ
    φ = (cj - 1 + rand(rng)) * dφ
    st = sin(θ)
    ct = cos(θ)
    u = (st * (cos(φ) * q.b1[1] + sin(φ) * q.b2[1]) + ct * q.axis[1],
         st * (cos(φ) * q.b1[2] + sin(φ) * q.b2[2]) + ct * q.axis[2],
         st * (cos(φ) * q.b1[3] + sin(φ) * q.b2[3]) + ct * q.axis[3])
    p = (q.scene.center[1] + q.scene.radius * u[1],
         q.scene.center[2] + q.scene.radius * u[2],
         q.scene.center[3] + q.scene.radius * u[3])
    return normalize3((p[1] - q.x0[1], p[2] - q.x0[2], p[3] - q.x0[3]))
end

# 方向 d の提案分布の立体角 pdf
function caustic_pdf(q::CausticProposal, d::Vec3)
    t, np = sphere_hit(q.x0, d, q.scene.center, q.scene.radius)
    t == Inf && return 0.0
    θ = acos(clamp(dot3(np, q.axis), -1.0, 1.0))
    φ = atan(dot3(np, q.b2), dot3(np, q.b1))
    φ < 0 && (φ += 2π)
    dθ = q.theta_max / q.nth
    dφ = 2π / q.nph
    i = min(floor(Int, θ / dθ) + 1, q.nth)
    j = min(floor(Int, φ / dφ) + 1, q.nph)
    q.mask[i, j] || return 0.0
    cosl = abs(dot3(np, d))
    cosl < 1e-12 && return 0.0
    sinθ = sin(θ)
    sinθ < 1e-12 && return 0.0
    return q.sinw[i, j] / q.total / (dθ * dφ) / (q.scene.radius^2 * sinθ) * t * t /
           cosl
end

# --- 混合サンプリング ------------------------------------------------------

aim_pdf(aim::Symbol, scene::GlassScene, x::Vec3, d::Vec3) =
    aim === :hole ? hole_pdf(scene, x, d) : spaced_pdf(scene, x, d)
aim_pdf(q::CausticProposal, scene::GlassScene, x::Vec3, d::Vec3) = caustic_pdf(q, d)

# 開口 (直接脱出) とコースティクス集合 (レンズ経由) の混合提案
struct MixedAim
    prop::CausticProposal
    hole_weight::Float64
end

aim_pdf(m::MixedAim, scene::GlassScene, x::Vec3, d::Vec3) =
    m.hole_weight * hole_pdf(scene, x, d) +
    (1 - m.hole_weight) * caustic_pdf(m.prop, d)

function sample_aim(aim::Symbol, scene::GlassScene, rng::AbstractRNG, x::Vec3)
    if aim === :sphere
        u = normalize3((randn(rng), randn(rng), randn(rng)))
        p = (scene.center[1] + scene.radius * u[1],
             scene.center[2] + scene.radius * u[2],
             scene.center[3] + scene.radius * u[3])
    else
        r = scene.hole_radius * sqrt(rand(rng))
        φ = 2π * rand(rng)
        p = (r * cos(φ), r * sin(φ), 1.0)
    end
    return normalize3((p[1] - x[1], p[2] - x[2], p[3] - x[3]))
end

sample_aim(q::CausticProposal, scene::GlassScene, rng::AbstractRNG, x::Vec3) =
    sample_caustic(q, rng)

function sample_aim(m::MixedAim, scene::GlassScene, rng::AbstractRNG, x::Vec3)
    if rand(rng) < m.hole_weight
        r = scene.hole_radius * sqrt(rand(rng))
        φ = 2π * rand(rng)
        p = (r * cos(φ), r * sin(φ), 1.0)
        return normalize3((p[1] - x[1], p[2] - x[2], p[3] - x[3]))
    end
    return sample_caustic(m.prop, rng)
end

# 混合分布でバウンス方向をサンプリングし、重み q_cosine / q_mix を返す
function sample_bounce(scene::GlassScene, aim, rng::AbstractRNG, x::Vec3, n::Vec3,
                       alpha::Float64)
    if alpha > 0.0 && rand(rng) < alpha
        d = sample_aim(aim, scene, rng, x)
        cos_surf = dot3(d, n)
        cos_surf <= 0 && return (d, 0.0)
        qa = aim_pdf(aim, scene, x, d)
        qmix = alpha * qa + (1 - alpha) * cos_surf / π
        return (d, (cos_surf / π) / qmix)
    end
    d = cosine_hemisphere(rng, n)
    cos_surf = dot3(d, n)
    qa = alpha > 0.0 ? aim_pdf(aim, scene, x, d) : 0.0
    qmix = alpha * qa + (1 - alpha) * cos_surf / π
    return (d, (cos_surf / π) / qmix)
end

"""
    caustic_sample(scene, rng, aim, alpha)

コースティクス経路の 1 サンプル。戻り値は (値, 開口から抜けたか)。
`aim` は狙う分布 (:hole, :sphere, または CausticProposal)、
`alpha` は混合比 (0 で素朴なコサインサンプリング)。
"""
function caustic_sample(scene::GlassScene, rng::AbstractRNG, aim, alpha::Float64)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    ok && return (scene.env, true)
    hs && return (0.0, false) # カメラが直接球を見た (この設定では起きない)

    d, wpdf = sample_bounce(scene, aim, rng, x, n, alpha)
    w = scene.albedo * wpdf
    (w == 0.0) && return (0.0, false)

    esc = escapes_after_lens(scene, x, d)
    return (esc ? w * scene.env : 0.0, esc)
end

# 1 セグメントを球の屈折込みで追跡する。
# 戻り値: (逃げたか, 次の点, 次の法線)
function trace_segment(scene::GlassScene, x::Vec3, d::Vec3)
    for _ in 1:16
        ok, hs, x, n = trace_glass(scene, x, d)
        ok && return (true, x, n)
        hs || return (false, x, n)
        entering = dot3(n, d) < 0
        nf = entering ? n : (-n[1], -n[2], -n[3])
        eta = entering ? 1.0 / scene.ior : scene.ior
        d, _ = refract(d, nf, eta)
    end
    return (false, x, (0.0, 0.0, 1.0))
end

"""
    glass_delta(scene, rng, aim, alpha, l; deep=false)

バウンス深度をレベルとした差分 Δ_l (ちょうど l バウンス目のレイで開口へ
抜けた寄与)。最初のバウンスだけ混合重点サンプリング (aim, alpha) を使い、
以降はコサインサンプリング。`deep = true` なら全バウンスで重点サンプリングする
(1 バウンス目以外は開口狙いのみ)。MLMC ではコスト C_l = l+1 とみなす。
"""
function glass_delta(scene::GlassScene, rng::AbstractRNG, aim, alpha::Float64,
                     l::Int; deep::Bool = false)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    ok && return l == 0 ? scene.env : 0.0
    hs && return 0.0

    w = 1.0
    for b in 0:l
        local d
        if b == 0 || deep
            d, wpdf = sample_bounce(scene, b == 0 ? aim : :hole, rng, x, n, alpha)
            w *= scene.albedo * wpdf
            w == 0.0 && return 0.0
        else
            d = cosine_hemisphere(rng, n)
            w *= scene.albedo
        end
        esc, x, n = trace_segment(scene, x, d)
        esc && return b == l ? w * scene.env : 0.0
    end
    return 0.0
end

"""
    glass_path_values(scene, rng, aim, alpha, L; deep=false)

1 本のパスを L バウンスまで追跡し、全レベルの差分 Δ_0..Δ_L を返す
(同一パス共有なので、各レベルの分散推定が 1 回の追跡で得られる)。
"""
function glass_path_values(scene::GlassScene, rng::AbstractRNG, aim,
                           alpha::Float64, L::Int; deep::Bool = false)
    out = zeros(L + 1)
    return glass_path_values!(out, scene, rng, aim, alpha, L; deep = deep)
end

"""
    glass_path_values!(out, scene, rng, aim, alpha, L; deep=false)

`glass_path_values` の in-place 版。`out` を再利用して割当を減らす
(length(out) ≥ L+1 が必要)。
"""
function glass_path_values!(out::Vector{Float64}, scene::GlassScene,
                            rng::AbstractRNG, aim, alpha::Float64, L::Int;
                            deep::Bool = false)
    length(out) >= L + 1 || error("out が短すぎる")
    fill!(out, 0.0)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    if ok
        out[1] = scene.env
        return out
    end
    hs && return out

    w = 1.0
    for b in 0:L
        local d
        if b == 0 || deep
            d, wpdf = sample_bounce(scene, b == 0 ? aim : :hole, rng, x, n, alpha)
            w *= scene.albedo * wpdf
            w == 0.0 && return out
        else
            d = cosine_hemisphere(rng, n)
            w *= scene.albedo
        end
        esc, x, n = trace_segment(scene, x, d)
        if esc
            out[b + 1] = w * scene.env
            return out
        end
    end
    return out
end

@inline _wparam(v::Float64, b::Int) = v
@inline _wparam(v::AbstractVector, b::Int) = v[min(b + 1, length(v))]

"""
    glass_delta_window(scene, rng, aim, alpha, l; lo=0.10, hi=1.0)

重み窓付きの差分 Δ_l (全バウンスで重点サンプリング)。
次の頂点の重みが `hi` を超えたら分裂 (k = ⌈w/hi⌉ 本に等分割)、
`lo` 未満なら確率 w/lo で生存させ重みを lo に置き換えるロシアンルーレット。
どちらも期待値を保つ。`lo`, `hi` はバウンスごとの値を持つベクトルでもよい
(レベル依存の窓)。戻り値は (値, 追跡したセグメント数)。
`(lo, hi) = (0.1, 1.0)` は効率の掃引 (experiments/weight_window_sweep.jl) で選んだ。
"""
function glass_delta_window(scene::GlassScene, rng::AbstractRNG, aim,
                            alpha::Float64, l::Int;
                            lo::Union{Float64, AbstractVector} = 0.10,
                            hi::Union{Float64, AbstractVector} = 1.0)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    ok && return (l == 0 ? scene.env : 0.0, 1)
    hs && return (0.0, 1)

    total = 0.0
    segments = 0
    stack = Tuple{Vec3, Vec3, Float64, Int}[(x, n, 1.0, 0)]
    while !isempty(stack)
        (x, n, w, b) = pop!(stack)
        d, wpdf = sample_bounce(scene, b == 0 ? aim : :hole, rng, x, n, alpha)
        wray = w * wpdf
        (wray == 0.0) && continue
        segments += 1
        esc, x2, n2 = trace_segment(scene, x, d)
        if esc
            b == l && (total += wray * scene.env)
            continue
        end
        b == l && continue

        lob = _wparam(lo, b)
        hib = _wparam(hi, b)
        wnext = wray * scene.albedo
        # ルーレット (下側)
        if wnext < lob
            rand(rng) * lob > wnext && continue
            wnext = lob
        end
        # 分裂 (上側)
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
    glass_path_values_window(scene, rng, aim, alpha, L; lo=0.25, hi=1.0)

重み窓付きで 1 本のパスを L まで追跡し、全レベルの Δ と
バウンスごとのセグメント数を返す: (Δ::Vector, segments_by_bounce::Vector{Int})。
"""
function glass_path_values_window(scene::GlassScene, rng::AbstractRNG, aim,
                                  alpha::Float64, L::Int;
                                  lo::Union{Float64, AbstractVector} = 0.25,
                                  hi::Union{Float64, AbstractVector} = 1.0)
    out = zeros(L + 1)
    seg = zeros(Int, L + 1)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    if ok
        out[1] = scene.env
        seg[1] = 1
        return (out, seg)
    end
    hs && return (out, seg)

    stack = Tuple{Vec3, Vec3, Float64, Int}[(x, n, 1.0, 0)]
    while !isempty(stack)
        (x, n, w, b) = pop!(stack)
        d, wpdf = sample_bounce(scene, b == 0 ? aim : :hole, rng, x, n, alpha)
        wray = w * wpdf
        (wray == 0.0) && continue
        seg[b + 1] += 1
        esc, x2, n2 = trace_segment(scene, x, d)
        if esc
            out[b + 1] += wray * scene.env
            continue
        end
        b == L && continue

        lob = _wparam(lo, b)
        hib = _wparam(hi, b)
        wnext = wray * scene.albedo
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
    return (out, seg)
end

"""
    mlmc_run_coupled(scene, aim, alpha, L; eps, pilot=20_000, rng, deep=false,
                     window=nothing)

パイロットの分散推定を同一パス共有で行う MLMC。
1 本のパスから全レベルの Δ_l が得られるので、パイロット n 本のコスト n(L+1) で
各レベル n サンプル分の V_l が得られる (レベルごとに独立に走らせるより効率的で、
レアイベントのレベルでも V_l が安定する)。割当と本番推定はレベルごとに行う。
"""
function mlmc_run_coupled(scene::GlassScene, aim, alpha::Float64, L::Int;
                          eps::Float64, pilot::Int = 20_000,
                          rng::AbstractRNG = Xoshiro(1), deep::Bool = false,
                          window::Union{Nothing, Tuple} = nothing)
    S1 = zeros(L + 1)
    S2 = zeros(L + 1)
    Seg = zeros(L + 1)
    for _ in 1:pilot
        if window === nothing
            ds = glass_path_values(scene, rng, aim, alpha, L; deep = deep)
        else
            ds, sb = glass_path_values_window(scene, rng, aim, alpha, L;
                                              lo = window[1], hi = window[2])
            Seg .+= sb
        end
        for l in 0:L
            S1[l + 1] += ds[l + 1]
            S2[l + 1] += ds[l + 1]^2
        end
    end
    V = zeros(L + 1)
    for l in 0:L
        m = S1[l + 1] / pilot
        V[l + 1] = max((S2[l + 1] / pilot - m * m) * pilot / (pilot - 1), 0.0)
    end

    # コストモデル: 素朴系は C_l = l+1、窓付きは実測セグメント数の累積平均
    C = window === nothing ? Float64.(1:(L + 1)) : max.(cumsum(Seg ./ pilot), 1.0)
    Sb = sum(sqrt.(V .* C))
    M = max.(1, ceil.(Int, 2 / eps^2 .* sqrt.(V ./ C) .* Sb))

    est = 0.0
    var = 0.0
    for l in 0:L
        if window === nothing
            m, _ = level_stats(() -> glass_delta(scene, rng, aim, alpha, l; deep = deep),
                               M[l + 1])
        else
            m, _ = level_stats(() -> glass_delta_window(scene, rng, aim, alpha, l;
                                                       lo = window[1], hi = window[2])[1],
                               M[l + 1])
        end
        est += m
        var += V[l + 1] / M[l + 1]
    end
    return (estimate = est, rmse = sqrt(var), V = V, M = M, C = C,
            cost = sum(M .* C))
end

"""
    glass_delta_cmc(scene, rng, l)
条件付きモンテカルロ: レベル 0 の脱出寄与を解析積分する。
カメラの床点が開口の軸上にあり球が無い場合に厳密で、
E[Δ_0] = albedo · env · rh² / (h² + rh²),  h = 1 - z_床。
l ≥ 1 は通常のサンプリングにフォールバックする。
"""
function glass_delta_cmc(scene::GlassScene, rng::AbstractRNG, l::Int)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    ok && return l == 0 ? scene.env : 0.0
    hs && return 0.0
    if l == 0
        h = 1.0 - x[3]
        return scene.albedo * scene.env * scene.hole_radius^2 /
               (h^2 + scene.hole_radius^2)
    end
    return glass_delta(scene, rng, :hole, 0.0, l)
end

"""
    glass_rr_second_moments(scene, rng, lref; npilot=20_000, aim=:hole, alpha=0.0)

同一パス共有で残り寄与の二次モーメントを推定する (最適 RR 用)。
S[t+1] = E[(現在の頂点から次の t+1 個の脱出寄与の和)²]。
"""
function glass_rr_second_moments(scene::GlassScene, rng::AbstractRNG, lref::Int;
                                npilot::Int = 20_000, aim = :hole,
                                alpha::Float64 = 0.0)
    S = zeros(lref + 1)
    for _ in 1:npilot
        vals = glass_path_values(scene, rng, aim, alpha, lref)
        rem = 0.0
        for b in lref:-1:0
            rem += vals[b + 1]
            S[lref - b + 1] += rem * rem
        end
    end
    return S ./ npilot
end

"""
    glass_delta_rr(scene, rng, aim, alpha, l, S; lambda=1.0)

残りの分散とコストに基づくロシアンルーレット付きの Δ_l。
頂点での生存確率 q = min(1, √(λ · w² · S[m+1] / (m + 1)))、m は残りバウンス数。
戻り値は (値, セグメント数)。
"""
function glass_delta_rr(scene::GlassScene, rng::AbstractRNG, aim, alpha::Float64,
                        l::Int, S::Vector{Float64}; lambda::Float64 = 1.0)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    ok && return (l == 0 ? scene.env : 0.0, 0)
    hs && return (0.0, 1)
    w = 1.0
    used = 0
    for b in 0:l
        local d
        if b == 0
            d, wpdf = sample_bounce(scene, aim, rng, x, n, alpha)
            w *= scene.albedo * wpdf
            w == 0.0 && return (0.0, used)
        else
            d = cosine_hemisphere(rng, n)
            w *= scene.albedo
        end
        used += 1
        esc, x, n = trace_segment(scene, x, d)
        if esc
            return b == l ? (w * scene.env, used) : (0.0, used)
        end
        b == l && return (0.0, used)

        m = l - b - 1
        qq = min(1.0, sqrt(lambda * w * w * S[m + 1] / (m + 1)))
        qq <= 0.0 && return (0.0, used)
        if qq < 1.0
            rand(rng) >= qq && return (0.0, used)
            w /= qq
        end
    end
    return (0.0, used)
end

"""
    glass_delta_window_hybrid(scene, rng, aim, alpha, l, S; lambda=1.0, hi=1.0)

ハイブリッド窓: 上側の分裂 (hi) は通常の重み窓のまま、下側の打ち切りだけを
残りの二次モーメント S_m に基づくルーレット
q = min(1, √(λ · w² · S[m+1] / (m + 1))) に置き換える。
戻り値は (値, セグメント数)。
"""
function glass_delta_window_hybrid(scene::GlassScene, rng::AbstractRNG, aim,
                                   alpha::Float64, l::Int, S::Vector{Float64};
                                   lambda::Float64 = 1.0, hi::Float64 = 1.0)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    ok && return (l == 0 ? scene.env : 0.0, 1)
    hs && return (0.0, 1)

    total = 0.0
    segments = 0
    stack = Tuple{Vec3, Vec3, Float64, Int}[(x, n, 1.0, 0)]
    while !isempty(stack)
        (x, n, w, b) = pop!(stack)
        d, wpdf = sample_bounce(scene, b == 0 ? aim : :hole, rng, x, n, alpha)
        wray = w * wpdf
        (wray == 0.0) && continue
        segments += 1
        esc, x2, n2 = trace_segment(scene, x, d)
        if esc
            b == l && (total += wray * scene.env)
            continue
        end
        b == l && continue

        wnext = wray * scene.albedo
        m = l - b - 1
        qq = min(1.0, sqrt(lambda * wnext * wnext * S[m + 1] / (m + 1)))
        qq <= 0.0 && continue
        if qq < 1.0
            rand(rng) >= qq && continue
            wnext /= qq
        end
        if wnext > hi
            k = max(2, ceil(Int, wnext / hi))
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
    glass_mimc_path_values(scene, rng, L1, L2; lo=0.10, hi=0.50, scale=false)

ガラス球シーン版の共有パス MIMC サンプラー。
1 本のパスを L1 まで追跡し、全インデックス (l1, l2) の混合差分 Δ を返す
(サイズ (L1+1) × (L2+1)、窓付き、球の屈折込み)。
"""
function glass_mimc_path_values(scene::GlassScene, rng::AbstractRNG, L1::Int,
                                L2::Int; lo::Float64 = 0.10,
                                hi::Float64 = 0.50, scale::Bool = false,
                                nee_hole::Bool = false, nee_glass::Bool = false,
                                aim = nothing, alpha::Float64 = 0.5)
    out = zeros(L1 + 1, L2 + 1)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    (ok || hs) && return out
    lows = [lo * (scale ? scene.albedo^b : 1.0) for b in 0:max(L1 - 1, 0)]
    highs = [hi * (scale ? scene.albedo^b : 1.0) for b in 0:max(L1 - 1, 0)]
    stack = Tuple{Vec3, Vec3, Float64, Int}[(x, n, 1.0, 0)]
    while !isempty(stack)
        (x, n, w, b) = pop!(stack)
        φ = 2π * rand(rng)
        ξ = rand(rng)
        prev = 0.0
        for l2 in 0:L2
            ne = nee_hole ?
                 nee_env_hole(x, n, l2, φ, scene.albedo, scene.hole_radius, ξ) :
                 nee_glass ?
                 nee_env_glass(x, n, l2, φ, scene.albedo, scene.hole_radius) :
                 nee_env(x, n, l2, φ, scene.albedo)
            out[b + 1, l2 + 1] += w * (ne - prev)
            prev = ne
        end
        b == L1 && continue

        local d
        local wnext
        if b == 0 && aim !== nothing
            d, wpdf = sample_bounce(scene, aim, rng, x, n, alpha)
            wnext = w * scene.albedo * wpdf
            wnext == 0.0 && continue
        else
            d = cosine_hemisphere(rng, n)
            wnext = w * scene.albedo
        end
        esc, x2, n2 = trace_segment(scene, x, d)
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
