# julia --startup-file=no experiments/rr_neural_surrogate_study.jl
# 新しいアプローチ: RR/最適停止の「パイロットで推定する状態依存 継続価値/二次モーメント」の
# ニューラル・サロゲート化が高速に成立するかを、閉じた最小二乗読み出しの固定隠れ特徴 (ELM 風) で
# 制御モデルの exact/seeded 検証する。
#
# 実トレーサ rr_optimal.jl / conditional_rr.jl / lsm_continuation_rr_bridge.jl は、バウンス/状態 z
# ごとの残り二次モーメント S_m や継続価値 μ を重いパイロット MC で推定する。ここではその高価な
# 関数 f(z) を既知の滑らかな hump とし、(a) 単一グローバル定数 (rr_optimal の global S_m),
# (b) K 固定 bin の条件付き平均 (conditional_rr の z 層別), (c) 固定ランダム ReLU 隠れ層 + 線形
# 読み出しの小さな学習サロゲート、の近似誤差を比較する。隠れ層 W,b は seed 固定・読み出し β は
# 閉じた最小二乗 (Φ\ t) で反復学習なし (= 高速・決定的・バックプロパ不要の random-feature/ELM)。
#
# 制御モデル (単一散乱・N=2, rr_path_variance/rr_control_variate と同じ): 頂点測定 h=1, albedo
# ρ=1/2, 未来 F=μ=hρ=1/2 は決定論。RR 生存 q の補償スコア h+Z μ/q の平均は q によらず h+μ=3/2,
# 分散 μ²(1-q)/q。ここでは f(z) を「状態 z の継続/二次モーメント target の形状」の代理として
# 0.5+0.9 z(1-z) としており、RR の 1/q 尤度マルチンゲール/CV hedge 自体は不変 (既存 exact core
# light_path_rr/rr_control_variate/rr_robust_policy_study)。サロゲートは q/hedge とパイロット推定
# を置き換えるだけで、1/q の不偏補償や ESS・重い裾・ゼロヒットは直さない (findings §3/§6)。
using Test, Random, LinearAlgebra, Printf

# 既知の状態依存 target (継続価値/S_m の滑らかな代理)。
target(z) = 0.5 + 0.9*z*(1-z)

# 固定隠れ ReLU 特徴 + 出力バイアス列 [1, φ_1..φ_H]; W,b は seed 固定の random feature。
features(z, W, b, H) = vcat(1.0, [max(0.0, W[h]*z + b[h]) for h in 1:H])
feature_matrix(zs, W, b, H) = reduce(hcat, [features(z, W, b, H) for z in zs])'  # N×(H+1)

bin_id(z, K) = min(K, floor(Int, z*K) + 1)

@testset "Learned continuation surrogate: global vs bins vs random-feature neural readout" begin
    rng = Xoshiro(20261227)
    Mtr, Nev, K = 40, 200, 4
    z_tr = rand(rng, Mtr)
    z_ev = collect(range(0.0, 1.0; length=Nev))
    t_tr = target.(z_tr)
    f_ev = target.(z_ev)

    # (a) グローバル定数 (最良定数 = 訓練平均)。
    c_global = sum(t_tr)/length(t_tr)
    sse_global_tr = sum((t_tr .- c_global).^2)
    mse_ev_global = sum((f_ev .- c_global).^2)/Nev
    # 定数候補 c_global±δ は SSE を増やす (射影/平均の最小性)。
    @test sum((t_tr .- (c_global+0.1)).^2) > sse_global_tr
    @test sum((t_tr .- (c_global-0.1)).^2) > sse_global_tr

    # (b) K bin 条件付き平均 (conditional_rr 層別)。bin 平均は各 bin の SSE 最小化。
    bin_sum = zeros(K); bin_cnt = zeros(Int, K)
    for (z, t) in zip(z_tr, t_tr)
        k = bin_id(z, K); bin_sum[k] += t; bin_cnt[k] += 1
    end
    bin_mean = [bin_cnt[k] > 0 ? bin_sum[k]/bin_cnt[k] : c_global for k in 1:K]
    pred_bins_tr = [bin_mean[bin_id(z,K)] for z in z_tr]
    pred_bins_ev = [bin_mean[bin_id(z,K)] for z in z_ev]
    sse_bins_tr = sum((t_tr .- pred_bins_tr).^2)
    mse_ev_bins = sum((f_ev .- pred_bins_ev).^2)/Nev
    @test sse_bins_tr <= sse_global_tr + 1e-12     # 層別は訓練 SSE で global 以下

    # (c) 固定 random-feature 神経サロゲート (ELM): 隠れ W,b 固定, 読み出し β を閉じた LS。
    Hmax = 32
    W = randn(rng, Hmax); bb = randn(rng, Hmax)
    function fit_eval(H)
        Φtr = feature_matrix(z_tr, W, bb, H)          # Mtr×(H+1), 先頭列 1 = 出力バイアス
        β = Φtr \ t_tr                                # 閉じた最小二乗読み出し (反復学習なし)
        Φev = feature_matrix(z_ev, W, bb, H)
        pred_tr = Φtr*β; pred_ev = Φev*β
        sse_tr = sum((t_tr .- pred_tr).^2)
        mse_ev = sum((f_ev .- pred_ev).^2)/Nev
        return sse_tr, mse_ev
    end
    sse_nn2,  mse_nn2  = fit_eval(2)
    sse_nn8,  mse_nn8  = fit_eval(8)
    sse_nn32, mse_nn32 = fit_eval(32)

    # 出力バイアス列(定数)を含むので LS 射影は定数モデルを含む -> 訓練 SSE は global 以下。
    @test sse_nn32 <= sse_global_tr + 1e-10
    # 保持した滑らかな hump では、層別/学習サロゲートは単一グローバル定数より held-out で明確に良い。
    @test mse_ev_bins < mse_ev_global
    @test mse_nn32 < mse_ev_global
    # 容量を増やすと訓練近似は改善 (大きなランダム特徴で hump をよりよく近似)。
    @test sse_nn32 <= sse_nn8 + 1e-10
    @test sse_nn8  <= sse_nn2 + 1e-10

    @printf("RR neural-surrogate pilot (Mtr=%d, Nev=%d, K=%d, seed=20261227):\n", Mtr, Nev, K)
    @printf("  global const: trainSSE=%.5f evalMSE=%.6f\n", sse_global_tr, mse_ev_global)
    @printf("  %d-bin means : trainSSE=%.5f evalMSE=%.6f\n", K, sse_bins_tr, mse_ev_bins)
    for (H, s, m) in ((2,sse_nn2,mse_nn2),(8,sse_nn8,mse_nn8),(32,sse_nn32,mse_nn32))
        @printf("  random-feature NN H=%2d: trainSSE=%.5f evalMSE=%.6f\n", H, s, m)
    end
    println("  -> learned conditional/neural readout replaces pilot S_m/continuation;")
    println("     surrogate fits conditional mean, NOT the 1/q heavy-tail/ESS lottery (cloud tracer remains).")
end
