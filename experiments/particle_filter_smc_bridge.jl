# julia --startup-file=no experiments/particle_filter_smc_bridge.jl
# FE->CG 橋渡し (逐次 MC / 粒子フィルタ SMC・Feynman-Kac 編): ブートストラップ粒子フィルタの
# リサンプリング・ESS・エビデンス推定を exact HMM oracle と種固定 MC で検証し、RR/IS/経路分割に接続。
#
# hmm_switching_filter.jl はガウス観測の決定論 forward 事後平均 (条件付き平均の最適性) を扱ったが、
# ここは粒子を使う逐次モンテカルロ (SMC) / ブートストラップ・フィルタ。離散 2 状態 HMM で:
#   状態 X∈{0,1}, 初期 π0=(1/2,1/2), 遷移 A (行=前状態, 列=次): 同じ状態に留まる 3/4, 切替 1/4。
#   観測 Y∈{0,1} の離散発行: P(Y=1|X=0)=1/4, P(Y=1|X=1)=3/4 (対称なノイズ付きチャネル)。
# forward 予測 pred=π A -> 尤度 L で更新・正規化すると、y=(1,1) の oracle フィルタ事後とエビデンスは
#   t1: pred=(1/2,1/2), 事後 (1/4,3/4), 周辺尤度 Z1=1/2;
#   t2: pred=(3/8,5/8), 事後 (1/6,5/6), 条件付き尤度 Z2=9/16; 結合エビデンス p(y)=Z1 Z2=9/32。
#
# 粒子フィルタ (SMC): N 粒子を A で伝播し尤度 w=L_y(X) で重み付け、W=w/Σw で正規化。ESS=1/ΣW²
#   (Kish, kish_ess/is_ess_identity) が縮退するとリサンプリング。多項リサンプリングの子孫 n_i は
#   E[n_i]=N W_i, E[Σ n_i]=N で、リサンプリング後の子は一様重み 1/N。これは「低重み粒子を間引き
#   高重みを複製するが E[n_i]/N=W_i で重み質量を保存する」RR の 1/q 補償 (rr_martingale_invariance の
#   q^d*(1/q^d)=1, optional_stopping_wald) や Poisson thinning/Galton-Watson 分岐と同じ不偏・マルチン
#   ゲール補償。フィルタの尤度推定 Zhat=Π_t (平均 w_t) は p(y_{1:T}) の不偏推定 (Feynman-Kac/SMC の
#   不偏エビデンス; particle MCMC の基礎)。
#
# FE <-> CG 対応: SMC/粒子フィルタは確率ボラティリティ・信用/HMM のフィルタリングと particle MCMC・
#   Feynman-Kac の高度 FE/逐次状態空間法。CG では光経路を頂点ごとに逐次構築 (潜在状態の伝播) し、
#   RR が低寄与経路を 1-q で間引き生存を 1/q で補償 (リサンプリング/間引きの不偏補償)、caustic 稀事象・
#   経路分割が高寄与経路を複製 (高重み粒子のリサンプリング/分岐, caustic_rare_event, branching_
#   extinction_galton_watson, poisson_thinning_superposition)、ESS/重み窓・クリップがリサンプ/打切り
#   トリガ (weight_window, weight_clipping_bias_variance, camera_pair_roulette)。エビデンス/正規化定数
#   推定は経路積分の全体量 (レンダリング方程式の積分・caustic 質量) の MC 推定に、forward フィルタは
#   再帰的光輸送/履歴フィルタ (hmm_switching_filter, history_*) に対応する。
# 注意: 小 HMM・大 N の exact/種固定 MC toy。高次元・非離散・実トレーサの光輸送/caustic firefly では
#   リサンプ/ESS は粒子相関・劣化 (RR の重み縮退と同じ) を伴い、稀事象は findings.md の「ほぼ 0 + 有界
#   スパイク」疎モデルで分散推定が最大のボトルネック。実証はクラウド Linux/Julia ランナー
#   (JULIA_DEPOT_PATH=/workspace/.setup/depot, --project=. GlassScene/BoxScene, Python 3.12) と実測が要る。
using Test, Printf, Random

# --- exact 離散 HMM (Rational): 2 状態, 対称遷移 3/4 stay, 観測 y=1 尤度 (1/4,3/4) ---
const A = [3//4 1//4; 1//4 3//4]          # 行=前状態, 列=次状態
const L1 = (1//4, 3//4)                   # P(y=1 | X=0), P(y=1 | X=1)
const L0 = (3//4, 1//4)                   # P(y=0 | ...)
const PI0 = (1//2, 1//2)

predict(pi, A) = (A[1,1]*pi[1] + A[2,1]*pi[2],
                  A[1,2]*pi[1] + A[2,2]*pi[2])
function update(pred, L)
    u = (pred[1]*L[1], pred[2]*L[2])
    z = u[1] + u[2]
    return (u[1]/z, u[2]/z), z
end

@testset "FE->CG bridge: exact HMM forward filter oracle and evidence" begin
    # 初期予測は定常一様 (対称 A, π0 一様)。
    pred1 = predict(PI0, A)
    @test pred1 == (1//2, 1//2)

    # y1=1: 事後 (1/4,3/4), 周辺尤度 Z1=1/2。
    pi1, z1 = update(pred1, L1)
    @test pi1 == (1//4, 3//4)
    @test z1 == 1//2

    # 対称性: y1=0 なら状態 0 優位の (3/4,1/4)。
    pi1_0, z1_0 = update(pred1, L0)
    @test pi1_0 == (3//4, 1//4)
    @test z1_0 == 1//2

    # t2 予測は持続性で定常 1/2 へ後退: (3/8,5/8)。
    pred2 = predict(pi1, A)
    @test pred2 == (3//8, 5//8)

    # y2=1: 事後 (1/6,5/6), 条件付き尤度 Z2=9/16。
    pi2, z2 = update(pred2, L1)
    @test pi2 == (1//6, 5//6)
    @test z2 == 9//16

    # 結合エビデンス p(y1=1,y2=1)=Z1 Z2=9/32 (粒子尤度推定の oracle 目標)。
    @test z1*z2 == 9//32

    # 全ステップで事後は正規化・各状態確率 [0,1]・尤度は正。
    for p in (pi1, pi2)
        @test p[1] + p[2] == 1
        @test 0 <= p[1] <= 1 && 0 <= p[2] <= 1
    end
    @test 0 < z1 && 0 < z2
end

@testset "SMC resampling compensation = RR/IS unbiased mass preservation" begin
    # 正規化重み W=(1/4,3/4), N=4 粒子。多項リサンプリングの子孫 n_i の平均。
    W = (1//4, 3//4)
    N = 4
    E_n = (N*W[1], N*W[2])
    @test E_n == (1, 3)
    @test E_n[1] + E_n[2] == N                 # E[Σ n_i] = N (粒子数保存)
    # リサンプル後の子は一様重み 1/N。E[n_i]/N = W_i で重み質量 W_i を保存 (RR 1/q 補償と同じ)。
    @test E_n[1]/N == W[1]
    @test E_n[2]/N == W[2]
    # 状態 1 のリサンプル後割合の期待 = W_1 = 3/4 (間引き/複製しても平均は歪まない)。
    @test W[2] == 3//4
    # ESS (Kish) は一様重みで N、縮退 W=(1,0) で 1。
    ess(Ws) = 1/sum(w^2 for w in Ws)
    @test ess((1//2, 1//2)) == 2
    @test ess((1//1, 0//1)) == 1
    @test ess(W) == 1/(1//16 + 9//16) == 8//5  # (1/4,3/4): 1/(10/16)=8/5
end

@testset "Seeded MC particle filter converges to exact filter and evidence" begin
    rng = MersenneTwister(20261227)
    N = 50_000
    stay = 0.75
    l0, l1 = 0.25, 0.75

    states = [rand(rng) < 0.5 ? 0 : 1 for _ in 1:N]   # π0 一様
    Zhat = 1.0
    post = Float64[]

    for (t, y) in enumerate((1, 1))
        # 伝播: A の stay=3/4, switch=1/4。
        for i in 1:N
            if rand(rng) > stay
                states[i] = 1 - states[i]
            end
        end
        # 尤度重み (観測 y=1): 状態 0 -> 1/4, 状態 1 -> 3/4。
        w = [s == 1 ? l1 : l0 for s in states]
        meanw = sum(w)/N
        Zhat *= meanw
        sw = sum(w)
        W = [wi/sw for wi in w]
        frac1 = sum(W[i] for i in 1:N if states[i] == 1)   # 自己正規化事後 P(X=1|y)
        push!(post, frac1)

        if t < 2
            # 多項リサンプリング (次ステップ用): E[n_i]=N W_i, 子は一様重み。
            cum = cumsum(W)
            newstates = similar(states)
            for k in 1:N
                u = rand(rng)
                idx = searchsortedfirst(cum, u)
                newstates[k] = states[min(idx, N)]
            end
            states = newstates
        end
    end

    @test isapprox(post[1], 0.75; atol=0.03)    # 3/4
    @test isapprox(post[2], 5/6; atol=0.03)     # 5/6
    @test isapprox(Zhat, 9/32; atol=0.025)      # 不偏エビデンス p(y1,y2)=9/32
    @test 0 <= post[1] <= 1 && 0 <= post[2] <= 1

    @printf("PF MC N=%d: P(X1=1|y1=1)=%.4f (3/4), P(X2=1|y=1,1)=%.4f (5/6), evidence Zhat=%.5f (9/32=%.5f)\n",
            N, post[1], post[2], Zhat, 9/32)
end
