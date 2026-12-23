# 履歴コストの時間予算 (Issue #8)
#
# 1 パスの時間と β 更新の時間を実測し、Amdahl の上限と再利用停止条件を出す。
#
#   julia --project=. experiments/history_time_budget.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf
using Test

function main()
    scene = GlassScene()
    rng = Xoshiro(1)
    glass_path_values(scene, rng, :hole, 0.0, 15) # ウォームアップ

    n = 2_000
    t0 = time()
    for _ in 1:n
        glass_path_values(scene, rng, :hole, 0.0, 15)
    end
    t_path = (time() - t0) / n

    Kw = randn(rng, 100)
    Hw = randn(rng, 100)
    m = 20_000
    t0 = time()
    acc = 0.0
    for _ in 1:m
        vK = var(Kw)
        vH = var(Hw)
        c = cov(Kw, Hw)
        b = mean(Hw) - mean(Kw)
        den = vK + vH - 2c + b^2
        acc += den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
    end
    t_upd = (time() - t0) / m

    @printf("\n1 パス (L=15): %.2e s\nβ 更新 (T=100): %.2e s\n", t_path, t_upd)
    @printf("更新/パス比 = %.4f\n", t_upd / t_path)

    # Amdahl: 更新部分を完全に省略したときの速度上限
    f = t_upd / (t_path + t_upd)
    @printf("更新の時間割合 f = %.4f → 完全省略時の速度上限 = %.4f\n", f,
            1 / (1 - f))

    # 再利用停止条件: ブレンドが MSE を R 倍に減らすとき、
    # コスト倍率 (1 + o) を考慮した実効効率 = R / (1 + o)。
    # o = t_upd/t_path として、R がこれを下回るなら再利用を止める。
    o = t_upd / t_path
    @printf("更新コスト o = %.4f → 再利用が得なのは MSE 削減率 R > %.4f のとき\n",
            o, 1 + o)

    # O(1) インクリメンタル更新
    T = 100
    bufK = randn(rng, T)
    bufH = randn(rng, T)
    sK = sum(bufK)
    sK2 = sum(bufK .^ 2)
    sH = sum(bufH)
    sH2 = sum(bufH .^ 2)
    sKH = sum(bufK .* bufH)
    pos = 1
    mm = 200_000
    newKs = randn(rng, mm)
    newHs = randn(rng, mm)
    t0 = time()
    for q in 1:mm
        oldK = bufK[pos]
        oldH = bufH[pos]
        nk = newKs[q]
        nh = newHs[q]
        sK += nk - oldK
        sK2 += nk^2 - oldK^2
        sH += nh - oldH
        sH2 += nh^2 - oldH^2
        sKH += nk * nh - oldK * oldH
        bufK[pos] = nk
        bufH[pos] = nh
        pos = pos % T + 1
        vK = (sK2 - sK^2 / T) / (T - 1)
        vH = (sH2 - sH^2 / T) / (T - 1)
        c = (sKH - sK * sH / T) / (T - 1)
        b = sH / T - sK / T
        den = vK + vH - 2c + b^2
        acc += den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
    end
    t_inc = (time() - t0) / mm
    @printf("\nインクリメンタル更新: %.2e s (O(T) 版の %.1f 倍速い)\n", t_inc,
            t_upd / t_inc)
    @printf("更新/パス比 = %.4f (以前 %.4f) → Amdahl 上限の実現度\n",
            t_inc / t_path, t_upd / t_path)

    # 正しさ: 同じ手続きで直接計算と一致するか
    vKd = (sK2 - sK^2 / T) / (T - 1)
    @test isapprox(vKd, var(bufK); atol = 1e-8)
    @test isapprox((sKH - sK * sH / T) / (T - 1), cov(bufK, bufH); atol = 1e-8)
    @test t_inc / t_path < 1

    # Roofline 見積り (flop 数は粗い仮定、時間のみ実測)
    flop_path = 15 * 100 # 仮定: 1 セグメントあたり ~100 flop
    thru_path = flop_path / t_path
    peak = 1e11 # 仮定: CPU ピーク ~100 GFLOP/s
    @printf("\nパス追跡: ~%d flop/パス → 実効 %.2e flop/s (ピーク仮定の %.3f%%)\n",
            flop_path, thru_path, 100 * thru_path / peak)
    @printf("モーメント更新 O(T): ~500 flop → %.2e flop/s\n", 500 / t_upd)
    @printf("インクリメンタル: ~20 flop → %.2e flop/s\n", 20 / t_inc)
    @printf("→ 全カーネルがピークの数%%以下: %s\n",
            thru_path < 0.05 * peak ? "レイテンシ・分岐律速" : "演算律速寄り")
    @test thru_path < 0.05 * peak

    # in-place 版による割当削減の実測
    nrep = 20_000
    t0 = time_ns()
    for _ in 1:nrep
        glass_path_values(scene, rng, :hole, 0.0, 15)
    end
    t_alloc = (time_ns() - t0) / 1e9 / nrep
    buf = zeros(16)
    t0 = time_ns()
    for _ in 1:nrep
        glass_path_values!(buf, scene, rng, :hole, 0.0, 15)
    end
    t_ip = (time_ns() - t0) / 1e9 / nrep
    @printf("\n割当削減: %.2e s → %.2e s (%.2f 倍)\n", t_alloc, t_ip, t_alloc / t_ip)

    # O(1) であることの実測: T を変えても更新コストは変わらないはず
    @printf("\nT 依存性 (更新あたり):\n")
    for TT in (10, 100, 1000)
        bK = randn(rng, TT)
        bH = randn(rng, TT)
        sKq = sum(bK)
        sK2q = sum(bK .^ 2)
        sHq = sum(bH)
        sH2q = sum(bH .^ 2)
        sKHq = sum(bK .* bH)
        pp = 1
        mq = 200_000
        nKs = randn(rng, mq)
        nHs = randn(rng, mq)
        t0q = time_ns()
        for q in 1:mq
            oK = bK[pp]
            oH = bH[pp]
            nK = nKs[q]
            nH = nHs[q]
            sKq += nK - oK
            sK2q += nK^2 - oK^2
            sHq += nH - oH
            sH2q += nH^2 - oH^2
            sKHq += nK * nH - oK * oH
            bK[pp] = nK
            bH[pp] = nH
            pp = pp % TT + 1
            acc += (sK2q - sKq^2 / TT) / (TT - 1)
        end
        @printf("  T=%4d: %.2e s/更新\n", TT, (time_ns() - t0q) / 1e9 / mq)
    end
end

main()
