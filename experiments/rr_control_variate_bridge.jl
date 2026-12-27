# julia --startup-file=no experiments/rr_control_variate_bridge.jl
# FE->CG 橋渡し (制御変数 / Rao-Blackwell 編): RR 経路の「既知の期待継続価値」を制御変数で
# hedge し、1/q 重みの RR 抽選ノイズを除去する exact/MC 対応コア。
#
# light_path_rr_bridge.jl (平均不偏・annuity/resolvent) と rr_path_variance_ess_bridge.jl
# (二次モーメント・1/q IS 重み・ESS) で、RR 付き経路スコアを
#   C = h + Z F / q
# と表した。Z~Bernoulli(q) は RR 生存抽選 (1=生存), F は生存後のランダムな未来経路スコアで
# 平均 μ=E[F], 二次モーメント S=E[F^2], 1/q は生存時の尤度比/IS 補償。μ は有限年金の継続部分
# hρ(1-ρ^{N-1})/(1-ρ) (無限ホライズンなら永久/resolvent hρ/(1-ρ)) に対応する。
#
# 素の RR 分散は Var(C)=S/q-μ^2 (rr_oracle_frontier と同じ)。未来 F=μ+D (既知平均 μ と未知の
# 残差 D=F-μ, E[D]=0) と分解すると、素の推定量は
#   C = h + Zμ/q + ZD/q
# で、「既知の μ」に掛かる RR 抽選ノイズ Zμ/q (平均 μ, 分散 μ^2(1-q)/q) まで 1/q 重みで
# 乗ってしまう。これが rr_oracle_frontier で固定 q の Var*Cost が q=1 最小 (q<1 は非効率)
# だった理由の一つ。
#
# 制御変数: 常に観測できる RR 抽選 Z (既知平均 E[Z]=q) を補助変数に
#   C_cv(β) = C - β(Z-q)
# とする。どの固定 β でも E[C_cv]=E[C]=h+μ で不偏 (β がパイロット/adjoint 近似でもバイアスは
# 増えない)。最適 β*=Cov(C,Z)/Var(Z)=μ/q で、Zμ/q をその期待 μ に置き換えて
#   C_cv* = h + μ + Z(F-μ)/q,   Var(C_cv*) = (S-μ^2)/q = Var(F)/q,
# 素からの除去分 = μ^2(1-q)/q。決定論的未来 F=μ (light_path の単一散乱子 N=2) なら残差 D=0 で
# 全経路 C_cv*=h+μ=3/2 のゼロ分散 (zero-variance IS / 完全制御と同じ理想)。未来がランダムでも
# 既知平均 μ の抽選ノイズだけを先に hedge し、未知の残差 F-μ だけを roulette する (= adjoint /
# 価値駆動 RR・期待値制御変数)。早期打ち切りの経路長コスト (Z=0 で F をサンプルしない) は
# そのままに、制御決済 μ は既知/adjoint 値なので高価な経路追跡は増えない。
#
# law of total variance / Rao-Blackwell:
#   Var(C) = Var(E[C|F]) + E[Var(C|F)] = Var(F) + S(1-q)/q.
# 完全条件付き E[C|F]=h+F は RR 抽選を完全に平均して S(1-q)/q を除去するが、F を全経路で
# サンプルする (= 早期打ち切りなし q=1 相当のコスト)。制御変数版は早期打ち切りを保ったまま
# 既知 μ の μ^2(1-q)/q を除去し、未知残差には 1/q が残る Var(F)/q を残す。
#
# FE <-> CG 対応辞書: Z/q 重み = IS 尤度比 / リスク中立確率 (zero_variance_is, rn_derivative_is,
#   esscher_tilt_is); β*=Cov/Var = 最適線形制御・hedge ratio (control_variate_linear,
#   hedge_ratio_basis_risk); Rao-Blackwell / total variance (rao_blackwell_total_variance,
#   rao_blackwell_conditioning, total_covariance_decomposition); 価値/状態依存の生存 q は
#   adjoint-driven RR・パイロット sqrt 配分 q∝sqrt(S_m/cost) (rr_optimal, conditional_rr)・
#   Neyman/Kelly/ESS/リスクパリティと同じ分散-コスト最適化。
# 関連 exact: light_path_rr_bridge, rr_path_variance_ess_bridge, rr_path_mc_convergence_bridge,
#   rr_oracle_frontier, rr_martingale_invariance, control_variate_linear, zero_variance_is,
#   rao_blackwell_total_variance。
using Test, Printf, Random

# --- 解析的 exact 関数 (Rational) ---
naive_var(S, μ, q) = S/q - μ^2                 # 素の RR 推定量の分散 (rr_oracle_frontier と同じ)
cv_beta(μ, q) = μ/q                            # 最適制御係数 Cov(C,Z)/Var(Z)
cv_var(S, μ, q) = (S - μ^2)/q                  # 最適 CV 後の分散 = Var(F)/q
cv_removed(μ, q) = μ^2*(1-q)/q                 # 既知平均 μ の RR 抽選ノイズ (CV で除去)
rb_removed(S, q) = S*(1-q)/q                   # 完全条件付き E[C|F] が RR 抽選から除去する分散

# 1 RR 頂点の分岐スコア (h=現在測定, q=生存, μ=期待継続, F=生存後の実現未来)。
naive_terminate(h) = h
naive_survive(h, F, q) = h + F/q
cv_terminate(h, μ) = h + μ                     # Z=0: 既知継続 μ を制御で決済 (F は未サンプル)
cv_survive(h, F, μ, q) = h + μ + (F - μ)/q     # Z=1: 残差 F-μ のみ 1/q で補償

@testset "FE->CG bridge: RR path control variate / Rao-Blackwell exact core" begin
    h = 1//1

    # === 決定論的未来 F=μ=hρ (単一散乱子 N=2, ρ=1/2): 既存橋渡しと同じ exact 値 ===
    ρ = 1//2
    μ = h*ρ                 # 1/2 = 有限年金の継続部分 (N=2 では hρ)
    S = μ^2                 # 1/4 = 未来が決定論的なので二次モーメントは平均²
    annuity_mean = h + μ    # 3/2 = h(1+ρ)

    for q in (1//2, 3//4)
        # 平均は q によらず h+μ (light_path_rr_bridge の不偏性)。
        @test (1-q)*naive_terminate(h) + q*naive_survive(h, μ, q) == annuity_mean

        # 素の分散は rr_path_variance_ess_bridge の N=2 閉形式 h²ρ²(1-q)/q。
        v_naive = naive_var(S, μ, q)
        @test v_naive == μ^2*(1-q)/q
        q == 1//2 && @test v_naive == 1//4
        q == 3//4 && @test v_naive == 1//12

        # 決定論的未来では残差 D=0 → CV 分散 0, 素の分散を全て除去 (完全制御/zero-variance)。
        @test cv_var(S, μ, q) == 0
        @test cv_removed(μ, q) == v_naive

        # 分岐ごとの CV スコアは Z=0/1 とも h+μ=3/2 で定数 (RR 抽選ノイズが完全に消える)。
        @test cv_terminate(h, μ) == annuity_mean
        @test cv_survive(h, μ, μ, q) == annuity_mean
    end
    @test cv_beta(μ, 1//2) == 1
    @test cv_beta(μ, 3//4) == 2//3

    # === ランダム未来 F∈{1/4,3/4} 各 1/2 (平均 μ=1/2=hρ の周りの mean-preserving spread) ===
    q = 1//2
    lo, hi, p_lo = 1//4, 3//4, 1//2
    μr = p_lo*lo + (1-p_lo)*hi          # 1/2
    Sr = p_lo*lo^2 + (1-p_lo)*hi^2      # 5/16
    @test μr == 1//2
    @test Sr == 5//16
    @test Sr - μr^2 == 1//16            # Var(F)

    # 3 分岐: 終了 (Z=0) 確率 1-q=1/2 / 生存+lo 確率 q*p_lo=1/4 / 生存+hi 確率 1/4。
    probs  = [1-q, q*p_lo, q*(1-p_lo)]
    Z      = [0, 1, 1]
    naive  = [naive_terminate(h), naive_survive(h, lo, q), naive_survive(h, hi, q)]
    cvstar = [cv_terminate(h, μr), cv_survive(h, lo, μr, q), cv_survive(h, hi, μr, q)]
    @test probs == [1//2, 1//4, 1//4]
    @test naive  == [1, 3//2, 5//2]
    @test cvstar == [3//2, 1, 2]

    wmean(x)  = sum(probs[k]*x[k] for k in eachindex(x))
    wmean2(x) = sum(probs[k]*x[k]^2 for k in eachindex(x))

    # 素の RR: 平均 3/2, 二次 21/8, 分散 3/8 (= S/q-μ²)。
    @test wmean(naive) == 3//2
    @test wmean2(naive) == 21//8
    @test wmean2(naive) - wmean(naive)^2 == 3//8
    @test naive_var(Sr, μr, q) == 3//8

    # 最適 CV: 平均 3/2 (不偏), 二次 19/8, 分散 1/8 = Var(F)/q。除去 1/4 = 2/3。
    @test wmean(cvstar) == 3//2
    @test wmean2(cvstar) == 19//8
    @test wmean2(cvstar) - wmean(cvstar)^2 == 1//8
    @test cv_var(Sr, μr, q) == 1//8
    @test cv_removed(μr, q) == 1//4
    @test cv_removed(μr, q) / naive_var(Sr, μr, q) == 2//3
    @test naive_var(Sr, μr, q) - cv_var(Sr, μr, q) == cv_removed(μr, q)

    # どの固定 β でも C_cv=C-β(Z-q) の平均は h+μr=3/2 (β が最適でなくてもバイアスなし)。
    for β in (0//1, 1//2, 1//1, 2//1, -1//1)
        cvβ = [naive[k] - β*(Z[k]-q) for k in eachindex(Z)]
        @test wmean(cvβ) == 3//2
    end

    # === law of total variance / Rao-Blackwell 分解 (ランダム未来) ===
    # Var(C)=Var(E[C|F])+E[Var(C|F)], E[C|F]=h+F は RR 抽選を完全平均する (早期打ち切りなし)。
    varF = Sr - μr^2                                   # 1/16
    @test varF == 1//16
    @test rb_removed(Sr, q) == 5//16                  # E[Var(C|F)] = S(1-q)/q
    @test varF + rb_removed(Sr, q) == naive_var(Sr, μr, q)   # 1/16 + 5/16 = 3/8

    # 完全 RB 推定量 h+F: 全経路で F をサンプルするが RR 抽選ノイズ 5/16 を除去し分散 1/16。
    rb = [h+lo, h+hi]
    rb_probs = [p_lo, 1-p_lo]
    rb_mean = sum(rb_probs[k]*rb[k] for k in 1:2)
    rb_var = sum(rb_probs[k]*(rb[k]-rb_mean)^2 for k in 1:2)
    @test rb_mean == 3//2
    @test rb_var == 1//16

    # CV 版は早期打ち切りを保ちつつ既知 μ の抽選ノイズ 4/16 を除去, 未知残差は Var(F)/q=2/16。
    @test cv_removed(μr, q) == 4//16
    @test cv_var(Sr, μr, q) == 2//16
    @test cv_removed(μr, q) < rb_removed(Sr, q)   # 完全 RB(5/16) > 平均 CV(4/16); 差は未知の未来偏差

    @printf("RR control-variate bridge: deterministic F=mu -> zero CV variance (constant %s); random F {1/4,3/4} q=1/2 naive Var=3/8 -> CV Var=1/8 (removed 1/4 = 2/3); total-var/RB 1/16+5/16=3/8\n",
            string(annuity_mean))
end

@testset "Seeded MC: RR control variate unbiased and variance reduction" begin
    rng = MersenneTwister(20261227)
    Npaths = 200_000
    h = 1.0; q = 0.5; μ = 0.5; lo = 0.25; hi = 0.75; p_lo = 0.5
    β = μ/q   # =1.0 最適制御係数 (oracle 継続平均 μ を使用; パイロット/adjoint 近似でも固定 β なら不偏)

    naive = Vector{Float64}(undef, Npaths)
    cvc   = Vector{Float64}(undef, Npaths)
    for k in 1:Npaths
        if rand(rng) > q                 # RR 終了 (確率 1-q): Z=0, F はサンプルしない
            naive[k] = h
            cvc[k]   = h + μ             # 制御決済: 既知の期待継続 μ を加える (経路は早期終了)
        else                             # 生存 (確率 q): Z=1, 物理未来 F をサンプル
            F = rand(rng) < p_lo ? lo : hi
            naive[k] = h + F/q
            cvc[k]   = h + μ + (F-μ)/q   # = naive - β(1-q); 残差 F-μ のみ 1/q 補償
        end
    end

    m_n = sum(naive)/Npaths
    v_n = sum((x-m_n)^2 for x in naive)/(Npaths-1)
    m_c = sum(cvc)/Npaths
    v_c = sum((x-m_c)^2 for x in cvc)/(Npaths-1)

    @test abs(m_n - 1.5) < 0.02
    @test abs(v_n - 3/8) < 0.03
    @test abs(m_c - 1.5) < 0.02         # 終了時に μ を加えても不偏 (E[C_cv]=h+μ)
    @test abs(v_c - 1/8) < 0.02
    @test v_c < v_n
    @test isapprox(v_c/v_n, (1/8)/(3/8); atol=0.08)   # CV は素の約 1/3 (2/3 削減)

    @printf("RR CV MC q=%.2f: naive mean=%.5f var=%.5f (exact 1.5, 0.375); CV mean=%.5f var=%.5f (exact 1.5, 0.125); ratio=%.3f (CV removes coin-on-known-mean noise)\n",
            q, m_n, v_n, m_c, v_c, v_c/v_n)
end
