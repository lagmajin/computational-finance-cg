using Test
using Random
using Statistics
using ComputationalFinanceCG

@testset "MLMC 1D トイ問題" begin
    est, variances = mlmc_estimate(L = 8, samples = 20_000)

    # 中点近似の極限 4/3 に収束する
    @test isapprox(est, EXACT_I; atol = 1e-2)

    # カップリングにより差分の分散はレベルとともに減少する
    @test variances[end] < variances[2]

    # 分散が小さいレベルほど最適サンプル数は少なくてよい
    m = mlmc_optimal_samples(variances, 2.0 .^ (0:8); ϵ = 1e-2)
    @test m[end] < m[2]
end

@testset "パストレーサ (箱型シーン)" begin
    # 白色炉テスト: albedo = 1 なら放射輝度は環境光 1 に等しい
    furnace = BoxScene(albedo = 1.0, env = 1.0)
    rng = Xoshiro(7)
    res = mlmc_run(l -> delta_sample(furnace, rng, l), 60; eps = 2e-2, pilot = 500)
    @test isapprox(res.estimate, 1.0; atol = 5 * res.rmse)

    # 単一レベル MC の参照値と一致する (albedo = 0.5)
    scene = BoxScene(albedo = 0.5, env = 1.0)
    rng2 = Xoshiro(11)
    n = 20_000
    s = 0.0
    s2 = 0.0
    for _ in 1:n
        v = plain_sample(scene, rng2, 60)
        s += v
        s2 += v * v
    end
    ref = s / n
    se = sqrt(max(s2 / n - ref^2, 0.0) / n)
    res2 = mlmc_run(l -> delta_sample(scene, rng2, l), 60; eps = 2e-2, pilot = 500)
    @test abs(res2.estimate - ref) < 4 * sqrt(res2.rmse^2 + se^2)
end

@testset "反対称変数" begin
    # 鏡映パスとの平均は同じ期待値を持つ (不偏)
    scene = BoxScene(albedo = 0.5, env = 1.0)
    rng = Xoshiro(9)
    n = 10_000
    m1, v1 = level_stats(() -> delta_sample(scene, rng, 2), n)
    m2, v2 = level_stats(() -> delta_sample_antithetic(scene, rng, 2), n)
    @test abs(m1 - m2) < 4 * sqrt(v1 / n + v2 / n)
end

@testset "MIMC (箱型シーン)" begin
    # 2 軸 (バウンス深度 × 角度層別) の混合差分の和は単一レベルの推定値と一致する
    scene = BoxScene(albedo = 0.5, env = 1.0)
    rng = Xoshiro(3)
    res = mimc_run((l1, l2) -> mimc_delta(scene, rng, l1, l2), 10, 3; eps = 1e-1,
                   pilot = 100)

    n = 5_000
    s = 0.0
    s2 = 0.0
    for _ in 1:n
        v = plain_nee_sample(scene, rng, 10, 3)
        s += v
        s2 += v * v
    end
    ref = s / n
    se = sqrt(max(s2 / n - ref^2, 0.0) / n)
    @test abs(res.estimate - ref) < 4 * sqrt(res.rmse^2 + se^2)

    # 共有サンプラーの (l1,l2) 値は単一インデックスの窓付き差分と同じ期待値
    m1, v1 = level_stats(() -> mimc_delta_window(scene, rng, 2, 1)[1], 20_000)
    m2, v2 = level_stats(() -> mimc_path_values(scene, rng, 2, 1)[3, 2], 20_000)
    @test abs(m1 - m2) < 4 * sqrt(v1 / 20_000 + v2 / 20_000)

    # 開口狙いの NEE は床点で解析値 ρ·E·rh²/(h²+rh²) に一致する
    # (開口コーンは ω_z > 0.9 なので E = 10)
    xf = (0.0, 0.0, -1.0)
    nf = (0.0, 0.0, 1.0)
    m4, _ = level_stats(() -> nee_env_hole(xf, nf, 8, 2π * rand(rng), 0.9, 0.12), 300)
    @test isapprox(m4, 0.9 * 10 * 0.12^2 / (2^2 + 0.12^2); atol = 1e-4)
end

@testset "適応 MIMC" begin
    scene = BoxScene(albedo = 0.5, env = 1.0)
    rng = Xoshiro(4)
    res = mimc_adaptive((l1, l2) -> mimc_delta(scene, rng, l1, l2), 12, 3; eps = 1e-1,
                        pilot = 100)
    @test res.keep[1, 1]
    # 下向き閉包になっている
    closed = true
    for l1 in 0:12, l2 in 0:3
        res.keep[l1 + 1, l2 + 1] || continue
        l1 > 0 && (closed &= res.keep[l1, l2 + 1])
        l2 > 0 && (closed &= res.keep[l1 + 1, l2])
    end
    @test closed
end

@testset "尾の集約推定と疎な MIMC" begin
    scene = BoxScene(albedo = 0.5, env = 1.0)
    rng = Xoshiro(1)

    # 1 パス内で Σ Δ = P が厳密に成り立つ
    P, D = coupled_path_values(scene, rng, 8, 2)
    @test abs(P - sum(D)) < 1e-12

    # 成長集合は (0,0) を含み下向き閉包
    g = mimc_grow(scene, Xoshiro(2), 8, 2; eps = 1e-1, n = 100)
    @test g.keep[1, 1]
    closed = true
    for l1 in 0:8, l2 in 0:2
        g.keep[l1 + 1, l2 + 1] || continue
        l1 > 0 && (closed &= g.keep[l1, l2 + 1])
        l2 > 0 && (closed &= g.keep[l1 + 1, l2])
    end
    @test closed

    # 固定集合上の推定は単一レベル参照と整合する
    ref_rng = Xoshiro(3)
    m, v = level_stats(() -> plain_nee_sample(scene, ref_rng, 8, 2), 4_000)
    se = sqrt(v / 4_000)
    res = mimc_fixed_set((l1, l2) -> mimc_delta(scene, rng, l1, l2), g.keep; eps = 2e-1,
                         pilot = 100)
    @test abs(res.estimate - m) < 4 * sqrt(res.rmse^2 + se^2)
end

@testset "ガラス球とレアイベント IS" begin
    # 屈折はスネルの法則を満たす
    d = ComputationalFinanceCG.normalize3((0.3, 0.1, -1.0))
    nrm = (0.0, 0.0, 1.0)
    eta = 1.0 / 1.5
    t, tir = refract(d, nrm, eta)
    @test !tir
    @test isapprox(sqrt(ComputationalFinanceCG.dot3(t, t)), 1.0; atol = 1e-10)
    cos1 = -ComputationalFinanceCG.dot3(nrm, d)
    cos2 = -ComputationalFinanceCG.dot3(nrm, t)
    @test isapprox(eta * sqrt(1 - cos1^2), sqrt(1 - cos2^2); atol = 1e-10)

    # 全反射: 法線成分が反転し、接線成分は保たれる
    dg = ComputationalFinanceCG.normalize3((0.99, 0.0, 0.141))
    nf = (0.0, 0.0, -1.0)
    t2, tir2 = refract(dg, nf, 1.5)
    @test tir2
    @test isapprox(ComputationalFinanceCG.dot3(t2, nf),
                   -ComputationalFinanceCG.dot3(dg, nf); atol = 1e-10)
    @test isapprox(t2[1], dg[1]; atol = 1e-10)

    # 重点サンプリングは不偏 (混合比 0 と 0.5 の平均が一致)
    scene = GlassScene()
    rng = Xoshiro(1)
    m1, v1 = level_stats(() -> caustic_sample(scene, rng, :hole, 0.0)[1], 20_000)
    m2, v2 = level_stats(() -> caustic_sample(scene, rng, :hole, 0.5)[1], 20_000)
    @test abs(m1 - m2) < 4 * sqrt(v1 / 20_000 + v2 / 20_000)

    # 混合提案 (開口 + コースティクス) の重みは平均 1 (pdf の正規化)
    prop = caustic_proposal(scene; nth = 32, nph = 64)
    aim = MixedAim(prop, 0.99)
    ok, hs, x, nrm = ComputationalFinanceCG.trace_glass(scene, scene.camera, scene.dir)
    s = 0.0
    s2 = 0.0
    m = 10_000
    for _ in 1:m
        _, w = ComputationalFinanceCG.sample_bounce(scene, aim, rng, x, nrm, 0.5)
        s += w
        s2 += w * w
    end
    mu = s / m
    @test abs(mu - 1.0) < 4 * sqrt((s2 / m - mu^2) / m)

    # 深度レベルの差分でも IS は不偏 (レベル固定で素朴と一致)
    m1, v1 = level_stats(() -> glass_delta(scene, rng, :hole, 0.0, 2), 20_000)
    m2, v2 = level_stats(() -> glass_delta(scene, rng, :hole, 0.5, 2), 20_000)
    @test abs(m1 - m2) < 4 * sqrt(v1 / 20_000 + v2 / 20_000)

    # 共有パスの各レベル値は単一レベルの差分と同じ期待値
    m3, v3 = level_stats(() -> glass_path_values(scene, rng, :hole, 0.5, 6)[3], 20_000)
    @test abs(m2 - m3) < 4 * sqrt(v2 / 20_000 + v3 / 20_000)

    # alpha = 0 なら深い IS は素朴と完全に一致する (同じ乱数消費)
    @test glass_delta(scene, Xoshiro(2), :hole, 0.0, 3; deep = true) ==
          glass_delta(scene, Xoshiro(2), :hole, 0.0, 3)

    # 重み窓付き推定器は不偏
    m4, v4 = level_stats(() -> glass_delta(scene, rng, :hole, 0.0, 2), 20_000)
    m5, v5 = level_stats(() -> glass_delta_window(scene, rng, :hole, 0.5, 2)[1], 20_000)
    @test abs(m4 - m5) < 4 * sqrt(v4 / 20_000 + v5 / 20_000)

    # 窓付きの MLMC パイプラインが動く (コストは実測ベース)
    res = mlmc_run_coupled(scene, :hole, 0.5, 6; eps = 2e-1, pilot = 200,
                           rng = Xoshiro(5), window = (0.25, 1.0))
    @test res.cost > 0
    @test isfinite(res.estimate)
    @test all(res.C .>= 1.0)

    # 最適 RR: q = 1 になるなら素朴と完全一致する
    @test glass_delta_rr(scene, Xoshiro(2), :hole, 0.0, 3, fill(1e12, 4);
                         lambda = 1.0)[1] == glass_delta(scene, Xoshiro(2), :hole, 0.0, 3)

    # ハイブリッド窓: ルーレットも分裂も起きなければ深い IS と完全一致する
    @test glass_delta_window_hybrid(scene, Xoshiro(2), :hole, 0.5, 2, fill(1e12, 3);
                                    lambda = 1.0, hi = 1e12)[1] ==
          glass_delta(scene, Xoshiro(2), :hole, 0.5, 2; deep = true)

    # 窓パラメータのベクトル指定は定数ベクトルなら固定値と一致する
    @test glass_delta_window(scene, Xoshiro(2), :hole, 0.5, 3; lo = fill(0.1, 3),
                             hi = fill(1.0, 3)) ==
          glass_delta_window(scene, Xoshiro(2), :hole, 0.5, 3; lo = 0.1, hi = 1.0)

    # MoM 分散推定は有界分布なら真値の近くに出る
    rngv = Xoshiro(4)
    vals = rand(rngv, 100_000)
    vmo, se = mom_variance(vals)
    @test abs(vmo - 1 / 12) < 4 * se + 1e-3

    # クリップ + Hill 尾補正も有界分布では真値の近くに出る
    hmo, hse = hill_moment(vals; B = 20)
    @test abs(hmo - 1 / 3) < 0.02

    # ガラス版共有 MIMC サンプラーは正しいサイズで有限値を返す
    mv = glass_mimc_path_values(scene, rng, 3, 2)
    @test size(mv) == (4, 3)
    @test all(isfinite, mv)

    # in-place 版は同じ乱数なら同じ結果
    buf = zeros(16)
    r1 = glass_path_values(scene, Xoshiro(3), :hole, 0.5, 15)
    r2 = glass_path_values!(buf, scene, Xoshiro(3), :hole, 0.5, 15)
    @test r1 == r2
    @test buf === r2
end

@testset "条件付き MC とロシアンルーレット" begin
    scene0 = GlassScene(; radius = 0.0, albedo = 0.9)
    rng = Xoshiro(6)

    # 条件付き MC はレベル 0 の分散を 0 にし、平均は素朴と一致する
    m1, v1 = level_stats(() -> glass_delta(scene0, rng, :hole, 0.0, 0), 20_000)
    m2, v2 = level_stats(() -> glass_delta_cmc(scene0, rng, 0), 20_000)
    @test v2 < 1e-15
    @test abs(m1 - m2) < 4 * sqrt(v1 / 20_000)

    # ロシアンルーレットは不偏 (エネルギー保存ルーレットは分散が小さい)
    scene = BoxScene(albedo = 0.9, env = 1.0)
    m3, v3 = level_stats(() -> delta_sample(scene, rng, 2), 200_000)
    m4, v4 = level_stats(() -> delta_sample_rr(scene, rng, 2; q = :albedo)[1], 200_000)
    @test abs(m3 - m4) < 4 * sqrt(v3 / 200_000 + v4 / 200_000)

    # 最適 RR: q = 1 になるなら素朴と完全一致する
    @test delta_sample_rr_opt(scene, Xoshiro(2), 3, fill(1e12, 4); lambda = 1.0)[1] ==
          delta_sample(scene, Xoshiro(2), 3)

    # ゲート付きサンプラーは有限値を返す
    v, used = delta_sample_gated(scene, rng, 2)
    @test isfinite(v)
    @test used >= 0
    @test delta_sample_rr_cond(scene, Xoshiro(2), 3, fill(1e12, 4, 4), 4;
                               lambda = 1.0)[1] == delta_sample(scene, Xoshiro(2), 3)
end

@testset "サブサンプリング CI" begin
    rngu = Xoshiro(5)
    vu = rand(rngu, 10_000)
    lo, hi = subsampling_ci(vu; s = 100)
    @test lo < 0.5 < hi
    @test hi > lo

    # 推奨窓長 = c/p̂ (クランプ付き)
    vv = zeros(100)
    vv[1:10] .= 1.0
    @test recommended_window(vv) == 3000
    @test recommended_window(vv; c = 30) == 300
    @test recommended_window(vv; tmax = 1000) == 1000
    @test recommended_window(vv; tmin = 5000) == 5000
end

@testset "走行モーメント" begin
    mt = MomentTracker(50)
    rngm = Xoshiro(3)
    Ks = randn(rngm, 200)
    Hs = randn(rngm, 200)
    for t in 1:200
        push_sample!(mt, Ks[t], Hs[t])
    end
    vK, vH, c, b = moments(mt)
    @test isapprox(vK, var(Ks[151:200]); atol = 1e-10)
    @test isapprox(vH, var(Hs[151:200]); atol = 1e-10)
    @test isapprox(c, cov(Ks[151:200], Hs[151:200]); atol = 1e-10)
    @test isapprox(b, mean(Hs[151:200]) - mean(Ks[151:200]); atol = 1e-12)
    # 差分比は直接計算と一致する
    D = Ks[151:200] .- Hs[151:200]
    @test isapprox(beta_diff(mt), clamp(sum(Ks[151:200] .* D) / sum(D .^ 2), 0.0, 1.0);
                   atol = 1e-12)
    # マルチスケール縮小: n0=0 は素の β̂、n0>0 は手計算の縮小値
    vKm, vHm, cm, bm = moments(mt)
    denm = vKm + vHm - 2cm + bm^2
    bshort = clamp((vKm - cm) / denm, 0.0, 1.0)
    @test isapprox(beta_multiscale(mt, 0.3; n0 = 0.0), bshort; atol = 1e-12)
    @test isapprox(beta_multiscale(mt, 0.3; n0 = 100.0),
                   (50 * bshort + 100 * 0.3) / 150; atol = 1e-12)
    # 窓が埋まる前は NaN
    @test isnan(moments(MomentTracker(10))[1])
end

@testset "再利用停止条件" begin
    # o = 0.003 なら R = 1.2 でも再利用が得
    @test reuse_worth(2.0, 0.003)
    @test reuse_worth(1.2, 0.003)
    # 更新コストが大きいと損
    @test !reuse_worth(1.2, 0.5)
    # パイロットを N_f フレームで償却すると閾値が下がる
    @test !reuse_worth(1.1, 0.003, 0.4, 1)
    @test reuse_worth(1.2, 0.003, 0.4, 10)
    @test reuse_worth(1.5, 0.003, 0.4, 1)
end
