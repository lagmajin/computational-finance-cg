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
# q_aim は開口 (mode = :hole) または球 (mode = :sphere) を狙う。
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

# 開口 (z=1 の半径 rh の円盤) を一様にサンプルしたときの立体角 pdf
@inline function hole_pdf(scene::GlassScene, x::Vec3, d::Vec3)
    d[3] <= 0 && return 0.0
    t = (1.0 - x[3]) / d[3]
    px = x[1] + t * d[1]
    py = x[2] + t * d[2]
    (px * px + py * py > scene.hole_radius^2) && return 0.0
    return 1.0 / (π * scene.hole_radius^2) * t * t / d[3]
end

# 混合分布でバウンス方向をサンプリングし、重み q_cosine / q_mix を返す
function sample_bounce(scene::GlassScene, rng::AbstractRNG, x::Vec3, n::Vec3,
                       mode::Symbol, alpha::Float64)
    if alpha > 0.0 && rand(rng) < alpha
        # 狙った分布から
        if mode === :sphere
            u = normalize3((randn(rng), randn(rng), randn(rng)))
            p = (scene.center[1] + scene.radius * u[1],
                 scene.center[2] + scene.radius * u[2],
                 scene.center[3] + scene.radius * u[3])
        else
            r = scene.hole_radius * sqrt(rand(rng))
            φ = 2π * rand(rng)
            p = (r * cos(φ), r * sin(φ), 1.0)
        end
        d = normalize3((p[1] - x[1], p[2] - x[2], p[3] - x[3]))
        cos_surf = dot3(d, n)
        cos_surf <= 0 && return (d, 0.0)
        qa = mode === :sphere ? spaced_pdf(scene, x, d) : hole_pdf(scene, x, d)
        qmix = alpha * qa + (1 - alpha) * cos_surf / π
        return (d, (cos_surf / π) / qmix)
    end
    d = cosine_hemisphere(rng, n)
    cos_surf = dot3(d, n)
    qa = 0.0
    if alpha > 0.0
        qa = mode === :sphere ? spaced_pdf(scene, x, d) : hole_pdf(scene, x, d)
    end
    qmix = alpha * qa + (1 - alpha) * cos_surf / π
    return (d, (cos_surf / π) / qmix)
end

"""
    caustic_sample(scene, rng, mode, alpha)

コースティクス経路の 1 サンプル。戻り値は (値, 開口から抜けたか)。
`mode` は狙う対象 (:hole または :sphere)、`alpha` は混合比
(0 で素朴なコサインサンプリング)。
"""
function caustic_sample(scene::GlassScene, rng::AbstractRNG, mode::Symbol,
                        alpha::Float64)
    ok, hs, x, n = trace_glass(scene, scene.camera, scene.dir)
    ok && return (scene.env, true)
    hs && return (0.0, false) # カメラが直接球を見た (この設定では起きない)

    d, wpdf = sample_bounce(scene, rng, x, n, mode, alpha)
    w = scene.albedo * wpdf
    (w == 0.0) && return (0.0, false)

    for _ in 1:16
        ok, hs, x, n = trace_glass(scene, x, d)
        ok && return (w * scene.env, true)
        hs || return (0.0, false)
        entering = dot3(n, d) < 0
        nf = entering ? n : (-n[1], -n[2], -n[3])
        eta = entering ? 1.0 / scene.ior : scene.ior
        d, tir = refract(d, nf, eta)
        tir && continue
    end
    return (0.0, false)
end
