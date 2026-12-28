# julia --startup-file=no experiments/pollaczek_khinchine_mg1_bridge.jl
# 性能工学/待ち行列: M/G/1 Pollaczek-Khinchine 平均待ち時間と「稀な長いジョブが第2モーメントで
# 混雑を支配する」exact core。M/M/1 (mm1_queue, 指数サービス)・Erlang B/C・Little と違い、
# サービス時間 S が一般 iid 分布でよく、平均 E[S] と負荷 ρ を固定したまま E[S²] (裾/ばらつき) が
# 平均待ちを決める。GPU/レンダラ・トレーサのコスト/スループットと、実 RR トレーサの重い裾・
# 稀な長い補償生存鎖 (rr_efficiency_multiseed, findings §3) に橋渡しする。
#
# M/G/1/FIFO, 到着 Poisson λ, サービス iid S, E[S]=1/μ, ρ=λ E[S]<1:
#   待ち時間(キュー) W_q = λ E[S²] / (2(1-ρ))     (Pollaczek-Khinchine)
#   システム時間   W   = W_q + E[S]
#   Little: L_q=λ W_q, L=λ W。
# M/M/1 (指数 S): E[S²]=2/μ² -> W_q=ρ/(μ-λ), W=1/(μ-λ) で mm1_queue.jl と一致。
# M/D/1 (決定論 S=1/μ): E[S²]=1/μ² で同じ ρ の M/M/1 の半分の待ち。
# 0-or-長い稀ジョブ (確率 p_long で L, 他は 0): 平均を合わせても E[S²]=p_long L² が大きく、
# 長いサービスの稀な発生が E[S²]/混雑・wall-clock 観測を支配する (inspection paradox /
# length-biased, compound_frequency_severity の E[S²]=Var+E[S]², findings §3 の疎有界スパイク・
# 有効試行 n·p/T*=c/p, 実 RR q=0.25 のゼロヒット/長生存・ESS 崩れと同じ第2モーメント機構)。
using Test, Printf

# Pollaczek-Khinchine 平均キュー待ち W_q。
pk_wq(λ, ES2, ρ) = λ*ES2/(2*(1-ρ))

@testset "M/G/1 Pollaczek-Khinchine: service second moment dominates wait at fixed mean load" begin
    # 全分布で E[S]=1/2, λ=1, ρ=λ E[S]=1/2, μ=2 (平均サービス・負荷を固定)。
    λ = 1//1
    ES = 1//2
    ρ = λ*ES
    μ = 2
    @test ρ == 1//2 && ρ < 1

    # (a) 決定論 M/D/1: S=1/2 一定, E[S²]=1/4。
    ES2_det = ES^2
    wq_det = pk_wq(λ, ES2_det, ρ)
    @test ES2_det == 1//4
    @test wq_det == 1//4                 # λ=1,ρ=1/2 で Wq=ES2/(2(1/2))=ES2
    w_det = wq_det + ES                 # 3/4
    lq_det, l_det = λ*wq_det, λ*w_det
    @test w_det == 3//4 && lq_det == 1//4 && l_det == 3//4

    # (b) 指数 M/M/1: E[S²]=2/μ²=1/2。Wq=ρ/(μ-λ), W=1/(μ-λ) で mm1_queue と一致。
    ES2_exp = 2//μ^2
    @test ES2_exp == 1//2
    wq_exp = pk_wq(λ, ES2_exp, ρ)
    @test wq_exp == 1//2
    @test wq_exp == ρ/(μ-λ)             # M/M/1 キュー待ち ρ/(μ-λ)
    w_exp = wq_exp + ES
    @test w_exp == 1                    # 1/(μ-λ)=1 (mm1_queue の W=L=1)
    lq_exp, l_exp = λ*wq_exp, λ*w_exp
    @test lq_exp == 1//2 && l_exp == 1

    # (c) 0-or-長い稀ジョブ: P(S=2)=1/4, P(S=0)=3/4。平均 1/2 を (a)(b) に揃えるが
    #     E[S²]=(1/4)*4=1, Var=1-1/4=3/4 と第2モーメント/ばらつきが最大。
    p_long, L_long = 1//4, 2
    ES_bim = p_long*L_long + (1-p_long)*0
    ES2_bim = p_long*L_long^2
    Var_bim = ES2_bim - ES_bim^2
    @test ES_bim == ES                  # 平均サービスは det/exp と同じ 1/2
    @test ES2_bim == 1
    @test Var_bim == 3//4
    wq_bim = pk_wq(λ, ES2_bim, ρ)
    @test wq_bim == 1                   # λ ES2 /(2(1-ρ)) = 1/(1) = 1
    w_bim = wq_bim + ES
    @test w_bim == 3//2
    lq_bim, l_bim = λ*wq_bim, λ*w_bim
    @test lq_bim == 1 && l_bim == 3//2

    # 平均・負荷固定のまま第2モーメントと待ち時間が単調増加: 稀な長いジョブが混雑を支配。
    @test ES2_det < ES2_exp < ES2_bim
    @test wq_det < wq_exp < wq_bim
    @test wq_det/wq_exp == 1//2          # 決定論は指数の半分の待ち
    @test wq_bim/wq_exp == 2             # 0-or-長は指数の 2 倍, 決定論の 4 倍
    @test wq_bim/wq_det == 4

    # Little の法則と W=Wq+E[S] が全分布で成立。
    for (wq, w, lq, l) in ((wq_det,w_det,lq_det,l_det),
                           (wq_exp,w_exp,lq_exp,l_exp),
                           (wq_bim,w_bim,lq_bim,l_bim))
        @test w == wq + ES
        @test lq == λ*wq && l == λ*w
    end

    # 長いサービスの稀な発生は E[S²]=Var+E[S]² と inspection paradox でも過重される。
    @test ES2_bim == Var_bim + ES_bim^2  # compound_frequency_severity のモーメント分解

    @printf("M/G/1 PK (lambda=1, E[S]=1/2, rho=1/2): Wq det=%.3f (ES2=1/4), exp=%.3f (1/2, M/M/1 rho/(mu-lambda)=1/2), rare-long=%.3f (ES2=1); rare/exp=%.1fx, rare/det=%.1fx wait\n",
            Float64(wq_det), Float64(wq_exp), Float64(wq_bim),
            Float64(wq_bim/wq_exp), Float64(wq_bim/wq_det))
end
