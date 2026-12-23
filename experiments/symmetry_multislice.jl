# 対称性ペアの ρ モデルを複数時間スライスへ適用 (箱型パストレーサ)
#
# 2 つの画素位置 (スライス) それぞれで x ↔ 2x0-x の対偶ペアを作り、
# 時間平均 (2 スライスの平均) の分散を共有乱数と独立乱数で比較する。
# モデル: 効率 = 1/(1+ρ)。共有なら ρ(F) (クロス共分散込み)、独立なら ρ̄ (分散重み付き)。
#
#   julia --project=. experiments/symmetry_multislice.jl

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

function run(base, x0a, x0b, delta, n; shared)
    rng = Xoshiro(1)
    va = Float64[]
    vb = Float64[]
    pa = Float64[]
    pb = Float64[]
    for _ in 1:n
        xa = x0a + delta * (2 * rand(rng) - 1)
        xb = x0b + delta * (2 * rand(rng) - 1)
        sa = rand(rng, UInt64)
        sb = shared ? sa : rand(rng, UInt64)
        push!(va, fval(base, xa, sa))
        push!(vb, fval(base, xb, sb))
        push!(pa, (fval(base, xa, sa) + fval(base, 2 * x0a - xa, sa)) / 2)
        push!(pb, (fval(base, xb, sb) + fval(base, 2 * x0b - xb, sb)) / 2)
    end
    vs = (var(va) + var(vb) + 2 * cov(va, vb)) / 4
    vp = (var(pa) + var(pb) + 2 * cov(pa, pb)) / 4
    eff = vs / (2 * vp)
    rho = 2 * vp / vs - 1
    rhoa = var(va) > 0 ? cov(va, reverse(va)) / var(va) : 0.0
    return (vs = vs, vp = vp, eff = eff, rho = rho,
            slice_rho = (rhoa = 0.0,))
end

function main()
    base = GlassScene(; radius = 0.0)
    x0a = 0.2
    x0b = 0.6
    delta = 0.2
    n = 20_000
    @printf("%-10s %12s %12s %10s %10s\n", "結合", "Var(単一)", "Var(ペア)",
            "効率", "実効ρ")
    for shared in (false, true)
        r = run(base, x0a, x0b, delta, n; shared = shared)
        @printf("%-10s %12.3e %12.3e %10.3f %10.3f\n",
                shared ? "共有" : "独立", r.vs, r.vp, r.eff, r.rho)
    end

    # スライス数を増やしたときの ρ̄ 希釈則の検証 (独立スライス)
    @printf("\n%-4s %10s %10s %10s %12s\n", "T", "実測ρ(平均)", "予測ρ̄", "効率",
            "Var(単一)")
    n2 = 10_000
    for positions in ((0.2, 0.6), (0.2, 0.4, 0.6), (0.2, 0.4, 0.6, 0.8))
        r = run_multi(base, positions, delta, n2)
        @printf("%-4d %10.3f %10.3f %10.3f %12.3e\n", length(positions),
                r.rho_avg, r.rho_bar, r.eff, r.var_s)
    end

    # ρ < 1 になる非対称配置 (広い画素) を混ぜる
    @printf("\n広い画素 (delta = 0.5):\n%-22s %-30s %10s %10s\n", "positions",
            "各スライス ρ_t", "実測ρ(平均)", "予測ρ̄")
    for positions in ((0.0, 0.45), (0.0, 0.2, 0.45), (0.0, 0.2, 0.45, 0.8))
        r = run_multi(base, positions, 0.5, n2)
        @printf("%-22s %-30s %10.3f %10.3f\n", string(positions),
                string(round.(r.rhots; digits = 3)), r.rho_avg, r.rho_bar)
    end

    # ρ<0 の探索: 球の影の境界を画素がまたぐ配置 (段差状の被積分関数)
    # 球を (0.2, 0.3, 0.2) に置くと影の中心が床の x≈0.5 に来る
    base2 = GlassScene(; center = (0.2, 0.3, 0.2))
    @printf("\nρ<0 の探索 (δ=0.3, 球を移動):\n%6s %10s %12s %12s %10s\n", "x0", "ρ",
            "Var(単一)", "Var(ペア)", "効率")
    for x0 in 0.2:0.1:0.8
        r = slice_stats(base2, x0, 0.3, n2)
        @printf("%6.1f %10.3f %12.3e %12.3e %10.3f\n", x0, r.rho, r.v, r.vp,
                r.v / (2 * r.vp))
    end

    # ρ<0 候補の頑健確認 (Hill 推定で分散を再推定)
    @printf("\nρ<0 候補の頑健確認 (n=100,000):\n%6s %10s %10s %10s %10s\n", "x0",
            "ρ(周辺)", "ρ(Hill)", "効率(周辺)", "効率(Hill)")
    for x0 in (0.2, 0.6)
        r = slice_stats(base2, x0, 0.3, 100_000)
        @printf("%6.1f %10.3f %10.3f %10.3f %10.3f\n", x0, r.rho, r.rho_h,
                1 / (1 + r.rho), 1 / (1 + r.rho_h))
    end

    # ρ の区間推定: E[p²] と E[s²] のサブサンプリング CI から上下限を作る
    @printf("\nρ の区間推定 (サブサンプリング CI, n=100,000, s=300):\n%6s %12s %12s %12s\n",
            "x0", "ρ 点推定", "ρ 下限", "ρ 上限")
    for x0 in (0.2, 0.6)
        vs, ps = slice_raw(base2, x0, 0.3, 100_000)
        lo_s, hi_s = subsampling_ci(vs .^ 2; s = 300)
        lo_p, hi_p = subsampling_ci(ps .^ 2; s = 300)
        ms = sum(vs .^ 2) / length(vs)
        mp = sum(ps .^ 2) / length(ps)
        @printf("%6.1f %12.3f %12.3f %12.3f\n", x0, 2 * mp / ms - 1,
                2 * lo_p / hi_s - 1, 2 * hi_p / lo_s - 1)
    end

    # 複数シードでの再現
    @printf("\n複数シードでの ρ (x0=0.2, δ=0.3, n=100,000):\n%6s %12s %12s %12s %10s\n",
            "seed", "ρ", "下限", "上限", "最大値")
    for seed in 1:4
        vs, ps = slice_raw(base2, 0.2, 0.3, 100_000; seed = seed)
        r = rho_ci(vs, ps)
        @printf("%6d %12.3f %12.3f %12.3f %10.3f\n", seed, r.rho, r.lo, r.hi,
                max(maximum(vs), maximum(ps)))
    end

    # Hill 推定との整合性 (不確実性込み)
    vs, ps = slice_raw(base2, 0.2, 0.3, 100_000; seed = 1)
    hs, ses = hill_moment(vs; B = 100)
    hp, sep = hill_moment(ps; B = 100)
    rho_h = 2 * hp / hs - 1
    se_h = 2 * sqrt((sep / hs)^2 + (hp * ses / hs^2)^2)
    @printf("\nHill: ρ = %.3f ± %.3f (1se) → 区間 [%.3f, %.3f]\n", rho_h, se_h,
            rho_h - 2 * se_h, rho_h + 2 * se_h)

    # 幾何の予測: 球を画素中心の真上 (y=0.4) に置くと ρ<0 になるか
    @printf("\n球を画素中心の真上に置くテスト (δ=0.3, n=100,000):\n%6s %12s %12s %12s\n",
            "x0", "ρ", "下限", "上限")
    for x0 in (0.2, 0.4, 0.6)
        sc = GlassScene(; center = (x0, 0.4, 0.2))
        vs, ps = slice_raw(sc, x0, 0.3, 100_000; seed = 1)
        r = rho_ci(vs, ps)
        @printf("%6.1f %12.3f %12.3f %12.3f\n", x0, r.rho, r.lo, r.hi)
    end

    # ρ が最小になる配置の探索 (有界なので周辺推定が使える)
    @printf("\nρ 最小の探索 (球 (0.2,0.3,0.2), δ=0.3, n=50,000, seed=1):\n%6s %10s %12s %10s\n",
            "x0", "ρ", "Var(単一)", "効率")
    for x0 in 0.0:0.05:0.4
        vs, ps = slice_raw(base2, x0, 0.3, 50_000; seed = 1)
        ms = sum(vs .^ 2) / length(vs)
        mp = sum(ps .^ 2) / length(ps)
        rho = 2 * mp / ms - 1
        @printf("%6.2f %10.3f %12.3e %10.3f\n", x0, rho, var(vs), 1 / (1 + rho))
    end

    # 安定配置 (Var 大) の ρ<0 を複数シードで再確認
    @printf("\n安定配置の ρ 複数シード確認 (δ=0.3, n=50,000):\n%6s %6s %10s %10s\n",
            "x0", "seed", "ρ", "効率")
    for x0 in (0.0, 0.10, 0.40)
        for seed in 1:3
            vs, ps = slice_raw(base2, x0, 0.3, 50_000; seed = seed)
            ms = sum(vs .^ 2) / length(vs)
            mp = sum(ps .^ 2) / length(ps)
            rho = 2 * mp / ms - 1
            @printf("%6.2f %6d %10.3f %10.3f\n", x0, seed, rho, 1 / (1 + rho))
        end
    end

    # 時間平均 (3 スライス) へ統合
    rm = run_multi(base2, (0.0, 0.10, 0.40), 0.3, 10_000)
    @printf("\n時間平均 (x0=0.0/0.10/0.40, T=3, n=10,000):\n")
    @printf("  実測 ρ = %.3f, 予測 ρ̄ = %.3f, 効率 = %.3f\n", rm.rho_avg,
            rm.rho_bar, 1 / (1 + rm.rho_avg))
end

# 単一スライスの生サンプル (単一値とペア平均)
function slice_raw(base, x0, delta, n; seed = 2)
    rng = Xoshiro(seed)
    vs = Float64[]
    ps = Float64[]
    for _ in 1:n
        x = x0 + delta * (2 * rand(rng) - 1)
        sd = rand(rng, UInt64)
        v = fval(base, x, sd)
        push!(vs, v)
        push!(ps, (v + fval(base, 2 * x0 - x, sd)) / 2)
    end
    return (vs, ps)
end

# ρ とサブサンプリング区間
function rho_ci(vs, ps; s = 300)
    lo_s, hi_s = subsampling_ci(vs .^ 2; s = s)
    lo_p, hi_p = subsampling_ci(ps .^ 2; s = s)
    ms = sum(vs .^ 2) / length(vs)
    mp = sum(ps .^ 2) / length(ps)
    return (rho = 2 * mp / ms - 1, lo = 2 * lo_p / hi_s - 1, hi = 2 * hi_p / lo_s - 1)
end

# 単一スライスの統計
function slice_stats(base, x0, delta, n)
    rng = Xoshiro(2)
    vs = Float64[]
    ps = Float64[]
    for _ in 1:n
        x = x0 + delta * (2 * rand(rng) - 1)
        sd = rand(rng, UInt64)
        v = fval(base, x, sd)
        push!(vs, v)
        push!(ps, (v + fval(base, 2 * x0 - x, sd)) / 2)
    end
    vv = var(vs)
    vp = var(ps)
    vh, _ = hill_moment(vs; B = 20)
    ph, _ = hill_moment(ps; B = 20)
    return (rho = 2 * vp / vv - 1, v = vv, vp = vp, rho_h = 2 * ph / vh - 1,
            v_h = vh, vp_h = ph)
end

# 複数スライスの時間平均 (各スライスは独立乱数)
function run_multi(base, positions, delta, n)
    T = length(positions)
    rng = Xoshiro(1)
    Vm = zeros(n, T)
    Pm = zeros(n, T)
    for k in 1:n
        for (t, x0) in enumerate(positions)
            x = x0 + delta * (2 * rand(rng) - 1)
            sd = rand(rng, UInt64)
            Vm[k, t] = fval(base, x, sd)
            Pm[k, t] = (fval(base, x, sd) + fval(base, 2 * x0 - x, sd)) / 2
        end
    end
    vs = vec(mean(Vm; dims = 2))
    ps = vec(mean(Pm; dims = 2))
    var_s = var(vs)
    var_p = var(ps)
    rho_avg = 2 * var_p / var_s - 1
    vts = [var(Vm[:, t]) for t in 1:T]
    rhots = [2 * var(Pm[:, t]) / vts[t] - 1 for t in 1:T]
    rho_bar = sum(vts .* rhots) / sum(vts)
    return (rho_avg = rho_avg, rho_bar = rho_bar, eff = var_s / (2 * var_p),
            var_s = var_s, rhots = rhots)
end

main()

# 空間再利用の安全距離の実測 (x0=0.2, 箱は [-1,1] なので d は 0.6 まで)
using Test
base_s = GlassScene(; center = (0.2, 0.3, 0.2))
rngs = Xoshiro(5)
ns = 10_000
v0 = Float64[]
for _ in 1:ns
    sd = rand(rngs, UInt64)
    push!(v0, fval(base_s, 0.6, sd))
end
r0 = mean(v0)
V0 = var(v0)
@printf("\n空間再利用の実測 (x0=0.6, V=%.2e):\n%6s %12s %12s %10s\n", V0, "d", "b(d)",
        "r(x0+d)", "b²/V")
for d in (0.0, 0.1, 0.2, 0.4)
    vals = Float64[]
    for _ in 1:ns
        sd = rand(rngs, UInt64)
        push!(vals, fval(base_s, 0.6 + d, sd))
    end
    b = mean(vals) - r0
    @printf("%6.1f %12.4e %12.4e %10.4f\n", d, b, mean(vals), b^2 / V0)
    @test b^2 / V0 < 1  # 箱内のどこでもバイアスは分散未満
end
