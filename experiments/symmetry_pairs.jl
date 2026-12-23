# 対称性ペアの時間平均モデル (Issue #1/#3 の延長)
#
# 画素内で x ↔ 1-x を組にするとき、効率は
#   効率 = Var(単一) / (2 Var(ペア平均)) = 1 / (1 + ρ)
# で決まる (ρ = f(x) と f(1-x) の相関)。
#   ρ = -1 (反対称): 分散 0、ρ = 0: 中立、ρ = +1 (対称): 2 倍損。
#
#   julia --project=. experiments/symmetry_pairs.jl

using Test
using Printf
using Statistics

function stats(f, u)
    n = length(u)
    vals = f.(u)
    m = sum(vals) / n
    v = sum((vals .- m) .^ 2) / (n - 1)
    paired = [(f(x) + f(1 - x)) / 2 for x in u]
    mp = sum(paired) / n
    vp = sum((paired .- mp) .^ 2) / (n - 1)
    cov = sum((vals .- m) .* (reverse(vals) .- m)) / (n - 1)
    rho = v > 0 ? cov / v : 0.0
    eff = vp > 0 ? v / (2 * vp) : Inf
    return (rho = rho, eff = eff, v = v, vp = vp)
end

@testset "対称性ペア: 効率 = 1/(1+ρ)" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    functions = [
        ("段差 (反対称)", x -> x < 0.5),
        ("中央の帯 (対称)", x -> abs(x - 0.5) < 0.25),
        ("ランプ (反対称)", x -> x),
        ("混合 (対称寄り)", x -> 0.5 + 0.4 * (x - 0.5)^2),
        ("非対称", x -> x < 0.3 ? 1.0 : 0.2),
    ]
    @printf("%-16s %10s %10s %10s %8s\n", "f", "ρ", "効率", "1/(1+ρ)", "Var(ペア)")
    for (name, f) in functions
        r = stats(f, u)
        @printf("%-16s %10.3f %10.3f %10.3f %8.2e\n", name, r.rho, r.eff,
                1 / (1 + r.rho), r.vp)
        if r.vp > 0
            @test isapprox(r.eff, 1 / (1 + r.rho); atol = 1e-10)
        else
            @test r.rho ≈ -1
        end
    end
end

# 時間平均 (2 スライス) への拡張:
#   独立スライス: ρ̄ = Σ V_t ρ_t / Σ V_t (分散重み付き) で効率 = 1/(1+ρ̄)
#   共有乱数:    F = (1/T) Σ f_t に対する ρ(F)
@testset "時間平均: ρ の平均化則" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    n = length(u)
    vare(f) = begin
        vals = f.(u)
        m = sum(vals) / n
        sum((vals .- m) .^ 2) / (n - 1)
    end
    covr(f, g) = begin
        vf = f.(u)
        vg = g.(u)
        mf = sum(vf) / n
        mg = sum(vg) / n
        sum((vf .- mf) .* (reverse(vg) .- mg)) / (n - 1)
    end
    rhof(f) = covr(f, f) / vare(f)

    fs = [(x -> abs(x - 0.5) < 0.25), (x -> x < 0.3 ? 1.0 : 0.2), (x -> x)]
    names = ("帯", "非対称", "ランプ")
    @printf("\n%-8s %-8s %8s %10s %10s %10s\n", "f1", "f2", "ρ̄", "効率(独立)",
            "ρ(F)", "効率(共有)")
    for (i, f1) in enumerate(fs), (j, f2) in enumerate(fs)
        # 独立スライス
        rho_bar = (vare(f1) * rhof(f1) + vare(f2) * rhof(f2)) /
                  (vare(f1) + vare(f2))
        var_s = (vare(f1) + vare(f2)) / 4
        var_p = ((1 + rhof(f1)) * vare(f1) / 2 + (1 + rhof(f2)) * vare(f2) / 2) / 4
        eff_ind = var_s / (2 * var_p)
        @test isapprox(eff_ind, 1 / (1 + rho_bar); atol = 1e-10)

        # 共有乱数: ベースラインも同じ x を共有する (Var(F))
        F = x -> (f1(x) + f2(x)) / 2
        rhoF = covr(F, F) / vare(F)
        var_p2 = (1 + rhoF) * vare(F) / 2
        eff_shared = vare(F) / (2 * var_p2)
        @test isapprox(eff_shared, 1 / (1 + rhoF); atol = 1e-10)

        @printf("%-8s %-8s %8.3f %10.3f %10.3f %10.3f\n", names[i], names[j],
                rho_bar, eff_ind, rhoF, eff_shared)
    end
end

# ゲート付き対偶 (Issue #1 × PR #2): 可視性抽選を共有したペアの ρ と効率
@testset "ゲート付き対偶: ρ と効率" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    for (name, f) in (("段差", x -> x < 0.5), ("帯", x -> abs(x - 0.5) < 0.25))
        y1 = Float64[]
        y2 = Float64[]
        for x in u, a in (0.0, 2.0), b in (0.0, 2.0)
            push!(y1, (a * f(x) + b * f(1 - x)) / 2)
            push!(y2, (a * f(1 - x) + b * f(x)) / 2)
        end
        m = mean(y1)
        v = mean((y1 .- m) .^ 2)
        cov = mean((y1 .- m) .* (y2 .- m))
        rho = cov / v
        su = f.(u)
        vs = mean((su .- mean(su)) .^ 2)
        eff = vs / v
        @printf("%-4s ρ_g = %7.3f  効率 = %6.3f  1/(1+ρ) = %6.3f\n", name, rho, eff,
                1 / (1 + rho))
        @test isapprox(eff, 1 / (1 + rho); atol = 1e-10)
    end
end

# ゲート付き対偶 × 2 スライス時間平均: 希釈則の確認
@testset "ゲート付き ρ̄ 希釈則 (2 スライス)" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    fs = ((x -> x < 0.5), (x -> abs(x - 0.5) < 0.25))
    Vt = Float64[]
    Rt = Float64[]
    for f in fs
        su = f.(u)
        V = mean((su .- mean(su)) .^ 2)
        y = [(a * f(x) + b * f(1 - x)) / 2
             for x in u, a in (0.0, 2.0), b in (0.0, 2.0)]
        m = mean(y)
        Vy = mean((y .- m) .^ 2)
        push!(Vt, V)
        push!(Rt, (2 * Vy / V) - 1)
    end
    rho_bar = (Vt[1] * Rt[1] + Vt[2] * Rt[2]) / (Vt[1] + Vt[2])

    sT = [(fs[1](x1) + fs[2](x2)) / 2 for x1 in u, x2 in u]
    Vst = mean((sT .- mean(sT)) .^ 2)
    Y = Float64[]
    for x1 in u, x2 in u, a1 in (0.0, 2.0), b1 in (0.0, 2.0),
        a2 in (0.0, 2.0), b2 in (0.0, 2.0)

        y1 = (a1 * fs[1](x1) + b1 * fs[1](1 - x1)) / 2
        y2 = (a2 * fs[2](x2) + b2 * fs[2](1 - x2)) / 2
        push!(Y, (y1 + y2) / 2)
    end
    VY = mean((Y .- mean(Y)) .^ 2)
    eff = Vst / VY
    @printf("ゲート付き 2 スライス: ρ̄ = %.3f, 効率 = %.3f, 2/(1+ρ̄) = %.3f\n",
            rho_bar, eff, 2 / (1 + rho_bar))
    @test isapprox(eff, 2 / (1 + rho_bar); atol = 1e-10)
end

# ゲート付き ρ̄ 希釈則の T スライス一般化: 効率 = 2/(1+ρ̄) は T に依存しないはず
@testset "ゲート付き ρ̄ 希釈則 (T スライス)" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    fs = ((x -> x < 0.5), (x -> abs(x - 0.5) < 0.25), (x -> 2x))
    gates = ((0.0, 0.0), (0.0, 2.0), (2.0, 0.0), (2.0, 2.0))
    @printf("%4s %8s %10s %12s\n", "T", "ρ̄", "効率", "2/(1+ρ̄)")
    for T in (1, 2, 3)
        fl = [fs[mod1(t, 3)] for t in 1:T]
        Vt = Float64[]
        Rt = Float64[]
        for f in fl
            su = f.(u)
            V = mean((su .- mean(su)) .^ 2)
            y = [(a * f(x) + b * f(1 - x)) / 2
                 for x in u, a in (0.0, 2.0), b in (0.0, 2.0)]
            m = mean(y)
            Vy = mean((y .- m) .^ 2)
            push!(Vt, V)
            push!(Rt, (2 * Vy / V) - 1)
        end
        rho_bar = sum(Vt .* Rt) / sum(Vt)

        sT = Float64[]
        for xs in Iterators.product(fill(u, T)...)
            push!(sT, sum(fl[t](xs[t]) for t in 1:T) / T)
        end
        Vst = mean((sT .- mean(sT)) .^ 2)

        Y = Float64[]
        for xs in Iterators.product(fill(u, T)...),
            gs in Iterators.product(fill(gates, T)...)

            push!(Y, sum((gs[t][1] * fl[t](xs[t]) + gs[t][2] * fl[t](1 - xs[t])) / 2
                         for t in 1:T) / T)
        end
        VY = mean((Y .- mean(Y)) .^ 2)
        eff = Vst / VY
        @printf("%4d %8.3f %10.3f %12.3f\n", T, rho_bar, eff, 2 / (1 + rho_bar))
        @test isapprox(eff, 2 / (1 + rho_bar); atol = 1e-10)
    end
end

# ペアリング写像の比較: 効率 = 1/(1+ρ) は π に依存する
@testset "ペアリング写像の比較" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    n = length(u)
    fs = (("段差", x -> x < 0.5), ("帯", x -> abs(x - 0.5) < 0.25),
          ("混合", x -> x < 0.3 ? 1.0 : 0.2))
    maps = (("鏡映 1-x", x -> 1 - x), ("シフト x+1/2", x -> mod(x + 0.5, 1.0)),
            ("恒等", x -> x))
    @printf("\n%-6s %-12s %8s %10s\n", "f", "π", "ρ", "効率")
    for (name, f) in fs
        vals = f.(u)
        m = mean(vals)
        v = mean((vals .- m) .^ 2)
        for (mname, pi) in maps
            pv = [(f(x) + f(pi(x))) / 2 for x in u]
            mp = mean(pv)
            vp = mean((pv .- mp) .^ 2)
            rho = vp > 0 ? 2 * vp / v - 1 : -1.0
            eff = vp > 0 ? v / (2 * vp) : Inf
            @printf("%-6s %-12s %8.3f %10.3f\n", name, mname, rho, eff)
            @test isapprox(eff, 1 / (1 + rho); atol = 1e-10)
        end
        # 分位 (ランク) ペア: f の順位で両端から組にする
        idx = sortperm(vals)
        optp = zeros(n)
        for k in 1:(n ÷ 2)
            i = idx[k]
            j = idx[n + 1 - k]
            optp[i] = (vals[i] + vals[j]) / 2
            optp[j] = optp[i]
        end
        vo = mean((optp .- mean(optp)) .^ 2)
        @printf("%-6s %-12s %8s %10s\n", name, "分位", "-",
                vo > 0 ? string(round(v / (2 * vo); digits = 3)) : "Inf")
        # 分位ペアは鏡映より悪化しない (最小分散)
        @test vo <= mean(((vals .+ f.(1 .- u)) ./ 2 .- m) .^ 2) + 1e-12
    end
end

# 部分共有: x とゲートの共有を分けて 2 スライス平均の分散を比較
@testset "部分共有 (x とゲート)" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    f1 = x -> x < 0.5
    f2 = x -> abs(x - 0.5) < 0.25
    gates = ((0.0, 0.0), (0.0, 2.0), (2.0, 0.0), (2.0, 2.0))
    function gated_var(share_x, share_gate)
        ys = Float64[]
        for g1 in gates, g2 in (share_gate ? (g1,) : gates)
            for i1 in 1:8, i2 in (share_x ? (i1,) : 1:8)
                x1 = u[i1]
                x2 = u[i2]
                y1 = (g1[1] * f1(x1) + g1[2] * f1(1 - x1)) / 2
                y2 = (g2[1] * f2(x2) + g2[2] * f2(1 - x2)) / 2
                push!(ys, (y1 + y2) / 2)
            end
        end
        return var(ys)
    end
    @printf("\n%10s %10s %12s\n", "x 共有", "ゲート共有", "Var(平均)")
    for share_x in (false, true), share_gate in (false, true)
        @printf("%10s %10s %12.5f\n", string(share_x), string(share_gate),
                gated_var(share_x, share_gate))
    end
end

# ペア内のゲート構造: 別々 (a·f(x) + b·f(1-x)) vs 共有 (a·(f(x)+f(1-x)))
@testset "ペア内ゲートの共有" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    for (name, f) in (("段差", x -> x < 0.5), ("帯", x -> abs(x - 0.5) < 0.25))
        for shared in (false, true)
            y1 = Float64[]
            y2 = Float64[]
            for x in u, a in (0.0, 2.0), b in (shared ? (a,) : (0.0, 2.0))
                if shared
                    push!(y1, a * (f(x) + f(1 - x)) / 2)
                    push!(y2, a * (f(1 - x) + f(x)) / 2)
                else
                    push!(y1, (a * f(x) + b * f(1 - x)) / 2)
                    push!(y2, (a * f(1 - x) + b * f(x)) / 2)
                end
            end
            m = mean(y1)
            v = mean((y1 .- m) .^ 2)
            cov = mean((y1 .- m) .* (y2 .- m))
            rho = v > 0 ? cov / v : NaN
            @printf("%-4s ゲート%s: ρ = %6.3f\n", name, shared ? "共有" : "別々", rho)
        end
    end
end

# ゲート確率 q の掃引: 重み 1/q の逆確率補正で平均コストは常に 1
@testset "ゲート確率 q の掃引" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    @printf("\n%-6s %6s %12s %12s\n", "f", "q", "効率(コスト1)", "効率(コスト2q)")
    for (name, f) in (("段差", x -> x < 0.5), ("帯", x -> abs(x - 0.5) < 0.25))
        su = f.(u)
        V = mean((su .- mean(su)) .^ 2)
        for q in (0.1, 0.25, 0.5, 0.75, 1.0)
            w = 1 / q
            combos = [((a, b), (a == 0 ? (1 - q) : q) * (b == 0 ? (1 - q) : q))
                      for a in (0.0, w) for b in (0.0, w)]
            ys = [((a * f(x) + b * f(1 - x)) / 2, pc)
                  for x in u for ((a, b), pc) in combos]
            m = sum(pc * y for (y, pc) in ys) / length(u)
            vy = sum(pc * (y - m)^2 for (y, pc) in ys) / length(u)
            eff1 = vy > 0 ? V / vy : Inf
            effc = vy > 0 ? V / (vy * 2q) : Inf # コスト = 2q
            @printf("%-6s %6.2f %10.3f %10.3f\n", name, q, eff1, effc)
        end
    end
end

# 時間方向の対偶: 隣接フレーム (δ だけ動いた) と鏡映で組にする
@testset "時間方向の対偶 (動き補償)" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    f = x -> x < 0.5
    s = f.(u)
    v = mean((s .- mean(s)) .^ 2)
    @printf("\n%6s %8s %10s\n", "δ", "ρ", "効率")
    for delta in (0.0, 0.125, 0.25, 0.5)
        y = [(f(x) + f(1 - x + delta)) / 2 for x in u]
        vy = mean((y .- mean(y)) .^ 2)
        rho = vy > 0 ? 2 * vy / v - 1 : -1.0
        @printf("%6.3f %8.3f %10s\n", delta, rho,
                vy > 0 ? string(round(v / (2 * vy); digits = 3)) : "Inf")
    end
end

# ペナンブラ (ランプ) と輝線バンプの対偶相関
@testset "ペナンブラとバンプ" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    @printf("\n%-22s %8s %10s\n", "f", "ρ", "効率")
    for (name, f) in (("段差 a=0.5", x -> x < 0.5 ? 1.0 : 0.0),
                     ("ランプ a=0.5 w=0.4", x -> clamp((x - 0.5) / 0.4, 0.0, 1.0)),
                     ("ランプ a=0.3 w=0.4", x -> clamp((x - 0.3) / 0.4, 0.0, 1.0)),
                     ("バンプ a=0.5 w=0.2", x -> exp(-((x - 0.5) / 0.2)^2)),
                     ("バンプ a=0.3 w=0.2", x -> exp(-((x - 0.3) / 0.2)^2)))
        vals = f.(u)
        m = mean(vals)
        v = mean((vals .- m) .^ 2)
        pv = [(f(x) + f(1 - x)) / 2 for x in u]
        mp = mean(pv)
        vp = mean((pv .- mp) .^ 2)
        rho = vp > 0 ? 2 * vp / v - 1 : -1.0
        @printf("%-22s %8.3f %10s\n", name, rho,
                vp > 0 ? string(round(v / (2 * vp); digits = 3)) : "Inf")
    end
end

# ワンホットゲート: 常にちょうど一方を重み 2 で追跡 (a + b = 2)
@testset "ワンホットゲート" begin
    u = [(k - 0.5) / 8 for k in 1:8]
    @printf("\n%-6s %8s %10s\n", "f", "ρ", "効率")
    for (name, f) in (("段差", x -> x < 0.5), ("帯", x -> abs(x - 0.5) < 0.25))
        su = f.(u)
        V = mean((su .- mean(su)) .^ 2)
        vals = Float64[]
        for x in u, coin in (true, false)
            push!(vals, coin ? f(x) : f(1 - x))
        end
        m = mean(vals)
        vy = mean((vals .- m) .^ 2)
        rho = vy > 0 ? 2 * vy / V - 1 : -1.0
        @printf("%-6s %8.3f %10s\n", name, rho,
                vy > 0 ? string(round(V / vy; digits = 3)) : "Inf")
    end
end
