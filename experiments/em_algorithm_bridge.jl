# julia --startup-file=no experiments/em_algorithm_bridge.jl
# 学習/潜在変数: EM アルゴリズム (Expectation-Maximization) のベルヌーイ混合 exact 1 更新。
# 教師あり学習読み出し (rr_neural_surrogate_study) の対になる、教師なし・混合/潜在構造の学習側。
# 観測 x∈{0,1}, K=2 成分, 混合 π, ベルヌーイ パラメータ p。
#   E-step: 成分 k の尤度 L_ik = p_k^{x_i}(1-p_k)^{1-x_i}, 責任度
#           r_ik = π_k L_ik / Σ_j π_j L_ij  (事後成分確率, 各 i で Σ_k r=1)。
#   M-step: N_k=Σ_i r_ik, π_new=N_k/N, S_k=Σ_i r_ik x_i, p_new=S_k/N_k (重み付き最尤)。
# EM は観測データ対数尤度を各 E/M で非減少にする (Csiszár-Tao の EM 単調性; ここは exp/log を
# 避けるため責任度・M-step の Rational 恒等式と 1 更新のみ exact 検証し、尤度単調性は定理として
# コメントに留める)。
#
# exact toy: x=(1,1,0), N=3, π=(1/2,1/2), p=(3/4,1/4)。
#   x=1: L=(3/4,1/4), πL=(3/8,1/8) -> r=(3/4,1/4)。 x=0: L=(1/4,3/4), πL=(1/8,3/8) -> r=(1/4,3/4)。
#   N_A=3/4+3/4+1/4=7/4, N_B=1/4+1/4+3/4=5/4; π_new=(7/12,5/12)。
#   S_A=3/4+3/4+0=3/2, S_B=1/4+1/4+0=1/2; p_A=(3/2)/(7/4)=6/7, p_B=(1/2)/(5/4)=2/5。
#
# FE<->CG/MC 対応: 責任度 r は混合 IS 提案の事後重み/成分割当。ce_mixture_update/
# ce_multiexit_mixture (エリート交差エントロピー混合提案), defensive_mixture_is/zero_variance_is
# (防御混合・最適提案), hmm_switching_filter (時間的潜在状態フィルタ; iid 混合ではない),
# gamma_poisson_rate/beta_binomial_credible (共役潜在率; 反復 EM ではなく閉じた事後),
# rr_optimal/conditional_rr の状態/層別 S (混合/ stratification) と接続。神経サロゲートが
# 教師ありで継続値を補間するのに対し、EM は pilot/IS 標本から混合・潜在構造を尤度で学ぶ側。
# 区別: CE 混合は交差エントロピー最適化で EM の尤度責任度/M-step ではない; HMM は時系列
# フィルタ/遷移で iid 混合の M-step とは別; 共役事後は 1 回の閉じた更新で反復 EM でない。
# 注意: 極小 1 更新・対称初期値の exact/toy。EM は局所最適・初期値依存で、実パイロット/
# caustic の重い裾・相関・非定常標本では混合推定も heavy-tail/ESS 不足 (findings §3/§6,
# rr_efficiency_multiseed)。マルチ seed/大 N・クラウド/実トレーサ・Python 側は別。
using Test

function estep(x, pi, p)
    N, K = length(x), length(p)
    r = [ begin
            L = x[i] == 1 ? p[k] : (1-p[k])
            num = pi[k]*L
            den = sum((pi[j]*(x[i] == 1 ? p[j] : (1-p[j]))) for j in 1:K; init=0//1)
            num/den
          end for i in 1:N, k in 1:K ]
    return r
end

function mstep(x, r)
    N, K = size(r)
    Nk = [sum(r[:, k]) for k in 1:K]
    pi_new = Nk ./ (N//1)                 # Rational/Rational で exact
    Sk = [sum(r[i, k]*x[i] for i in 1:N; init=0//1) for k in 1:K]
    p_new = [Sk[k]/Nk[k] for k in 1:K]   # 重み付き成功数 / 責任度合計
    return pi_new, p_new, Nk, Sk
end

@testset "Bernoulli mixture EM: exact E responsibilities and M-step update" begin
    x = (1, 1, 0)
    pi = (1//2, 1//2)
    p = (3//4, 1//4)

    r = estep(x, pi, p)
    pi_new, p_new, Nk, Sk = mstep(x, r)

    # E-step 責任度 (行ごとに正規化, 非負)。
    @test size(r) == (3, 2)
    for i in 1:3
        @test r[i,1] + r[i,2] == 1
        @test r[i,1] >= 0 && r[i,2] >= 0
    end
    @test r[1,1] == 3//4 && r[1,2] == 1//4   # x=1
    @test r[2,1] == 3//4 && r[2,2] == 1//4   # x=1
    @test r[3,1] == 1//4 && r[3,2] == 3//4   # x=0

    # M-step 責任度合計・混合比。
    @test Nk[1] == 7//4 && Nk[2] == 5//4
    @test sum(Nk) == 3
    @test pi_new[1] == 7//12 && pi_new[2] == 5//12
    @test sum(pi_new) == 1

    # 重み付き成功数と更新後ベルヌーイ パラメータ (A は成功側へ, B はゼロ側へ)。
    @test Sk[1] == 3//2 && Sk[2] == 1//2
    @test p_new[1] == 6//7 && p_new[2] == 2//5
    @test 0 < p_new[1] < 1 && 0 < p_new[2] < 1
    @test p_new[1] > p[1] && p_new[2] > p[2]   # データ (2/3 成功) に向けて更新

    # 対称特殊化: p_A=p_B なら x によらず責任度は 1/2 ずつ (対称性の exact 検算)。
    rsym = estep((0,1), (1//2,1//2), (1//3,1//3))
    @test all(isapprox.(rsym, 1//2; atol=1e-12))

    println("EM Bernoulli mixture: r(x=1)=(3/4,1/4), r(x=0)=(1/4,3/4); Nk=(7/4,5/4);")
    println("  pi -> (7/12,5/12), p -> (6/7,2/5); responsibilities normalize, weighted M-step exact.")
end
