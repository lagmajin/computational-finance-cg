# julia --startup-file=no experiments/hyperbolic_discounting.jl
# 双曲割引と時間非整合 (preference reversal) の exact core（行動経済学・異時点選択）。
# 指数割引 D_exp(t)=δ^t は時間整合（共通の遅延で選好は変わらない）だが、
# 双曲割引 D_hyp(t)=1/(1+kt) は短期の割引率が高く、共通遅延 T で SS/LL 選好が反転する。
# prospect_loss_aversion.jl が損失/確率の行動バイアスなら、こちらは時間・計画の行動モデル。
# history_time_budget / temporal_antithetic / pixel 時間予算の「将来サンプル・フレーム」の
# 主観的重みづけと、規範的な指数/割引・最適計画 (EVPI/EVSI) の対比にも接続する。
using Test, Printf

d_hyp(t, k=1//1) = 1 / (1 + k*t)
d_exp(t, δ) = δ^t
hv(R, delay, k=1//1) = R * d_hyp(delay, k)

@testset "Hyperbolic discounting: present bias and preference reversal" begin
    k = 1//1
    Δ = 1   # SS と LL の間隔
    T = 3   # 共通に追加する将来遅延

    # 割引関数の性質: D(0)=1、単調減少、短期の per-step 割引因子が長期より小さい。
    @test d_hyp(0, k) == 1
    @test d_hyp(1, k) == 1//2
    @test d_hyp(10, k) == 1//11
    @test d_hyp(0, k) > d_hyp(1, k) > d_hyp(10, k)
    @test d_hyp(1, k)/d_hyp(0, k) < d_hyp(10, k)/d_hyp(9, k)  # 短期 1/2 < 長期 10/11

    # 反転ウィンドウ: 5/4 < Rl/Rs=3/2 < 2。
    Rs, Rl = 2, 3
    ratio = Rl // Rs
    near_thr = 1 + k*Δ                       # 2
    far_thr = (1 + k*(T+Δ)) / (1 + k*T)      # 5/4
    @test far_thr == 5//4
    @test near_thr == 2
    @test far_thr < ratio < near_thr

    # 近い選択: SS=Rs が即時 (delay 0)、LL=Rl が Δ 後。SS を選ぶ (2 > 3/2)。
    Vss_near = hv(Rs, 0, k)
    Vll_near = hv(Rl, Δ, k)
    @test Vss_near == 2
    @test Vll_near == 3//2
    @test Vss_near > Vll_near

    # 遠い選択: 両者を T だけ先送り。SS at T, LL at T+Δ。LL を選ぶ (3/5 > 1/2)。
    Vss_far = hv(Rs, T, k)
    Vll_far = hv(Rl, T+Δ, k)
    @test Vss_far == 1//2
    @test Vll_far == 3//5
    @test Vll_far > Vss_far                  # 同じ報酬・間隔なのに選好が反転

    # 指数割引は時間整合: 共通遅延 δ^T は両者の比を変えず、近/遠で選好は変わらない。
    δ = 1//2
    @test d_exp(0, δ) == 1
    @test d_exp(1, δ) == 1//2
    # 遠方の比 Vll_far/Vss_far = (Rl/Rs) δ^Δ で T に依存しない (近傍と同じ)。
    ratio_near_exp = (Rl * d_exp(Δ, δ)) / (Rs * d_exp(0, δ))
    ratio_far_exp = (Rl * d_exp(T+Δ, δ)) / (Rs * d_exp(T, δ))
    @test ratio_near_exp == ratio_far_exp
    # δ=1/2 では近傍も遠方も SS 優位のまま (反転しない)。
    @test Rs > Rl*δ^Δ
    @test Rs*δ^T > Rl*δ^(T+Δ)

    @printf("Hyperbolic reversal: k=1 Rs=%s Rl=%s gap=%s; near SS now V=%s>LL %s; far +T=%s SS=%s < LL=%s (preference reverses); exponential delta=%s time-consistent\n",
            string(Rs), string(Rl), string(Δ), string(Vss_near), string(Vll_near),
            string(T), string(Vss_far), string(Vll_far), string(δ))
end
