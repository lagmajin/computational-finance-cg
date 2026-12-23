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
    @test t_upd / t_path < 1 # 更新コストは 1 パス未満
end

main()
