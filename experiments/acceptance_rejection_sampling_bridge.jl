# julia --startup-file=no experiments/acceptance_rejection_sampling_bridge.jl
# FE->CG 橋渡し (MC サンプリング基礎): 受理・棄却 (acceptance-rejection) 法の exact core。
#
# 目標分布 p から直接サンプルしにくいとき、提案 q と包絡定数 M (p(x) <= M q(x) for all x) を使う。
# X~q, U~U[0,1] を提案し、U <= p(X)/(M q(X)) なら受理、そうでなければ棄却して再試行する。
# 離散 3 outcome の exact モーメントで、(1) 包絡条件、(2) 全体受理率 1/M、(3) 受理標本の分布が
# 正確に p になること、(4) 受理までの試行回数が幾何平均 M・棄却 M-1 を Rational で検証する。
#
# CG/FE 対応と境界:
#   - レンダリングでは逆 CDF が無い BRDF/光源/位相関数・自由飛行の提案に使われる。
#     Woodcock/null-collision (woodcock_null_collision_bridge, freeflight_collision_mc_bridge) は
#     不均一 体積の「連続・特殊」棄却: メジャラント σ̄ で候補を出し、実衝突 σ(x)/σ̄ で受理、
#     null は同じ媒体から続行する。一般の受理・棄却は棄却した提案を捨てて再試行し、受理標本は p。
#   - IS (zero_variance_is / defensive_mixture_is / esscher_tilt_is / rn_derivative_is) は棄却せず
#     全提案を尤度比 p/(Mq) で重み付ける。受理・棄却と IS は同じ包絡/提案から出る代替戦略。
#   - 棄却までの幾何的停止は Wald/optional stopping・inverse_binomial_stopping、競合提案は
#     exponential_race / poisson_thinning_superposition と接続。
# 注意: 小さな離散 exact toy。実レンダラは連続・高次元で、緩い M は受理率低下・密媒体 null 効率、
# 混合/適応提案や実トレーサ/クラウド実測は別。
using Test, Printf

# 3 離散 outcome: 目標 p, 一様提案 q, 包絡 M = max_x p(x)/q(x)。
const p_target = [1//2, 1//4, 1//4]
const q_prop   = [1//3, 1//3, 1//3]
const M_env    = 3//2

ratios() = [p_target[i]/q_prop[i] for i in 1:3]
accept_threshold(i) = p_target[i]/(M_env*q_prop[i])  # a_i = (p_i/q_i)/M, 0..1
joint_accept(i) = q_prop[i]*accept_threshold(i)      # q_i a_i = p_i/M (受理同時確率)

@testset "Acceptance-rejection: envelope, rate 1/M, accepted law = p, geometric attempts" begin
    r = ratios()
    @test r == [3//2, 3//4, 3//4]
    @test maximum(r) == M_env == 3//2

    # 包絡条件 M q(x) >= p(x); x=1 でタイト (等号)。
    for i in 1:3
        @test M_env*q_prop[i] >= p_target[i]
    end
    @test M_env*q_prop[1] == p_target[1] == 1//2

    # 受理閾値 a=(1,1/2,1/2); 全体受理率 Σ q a = 1/M = 2/3。
    a = [accept_threshold(i) for i in 1:3]
    @test a == [1//1, 1//2, 1//2]
    @test sum(joint_accept(i) for i in 1:3) == 1/M_env
    @test sum(q_prop[i]*a[i] for i in 1:3) == 2//3

    # 受理同時質量 q a = p/M; 受理条件付き分布 (q a)/(1/M) = p。
    for i in 1:3
        @test joint_accept(i) == p_target[i]/M_env
        @test joint_accept(i)/(1/M_env) == p_target[i]
    end
    @test [joint_accept(i)/(1/M_env) for i in 1:3] == p_target

    # 初回受理までの試行回数 ~ Geometric(1/M): 平均 M, 受理前棄却 M-1。
    @test 1/(1/M_env) == M_env == 3//2
    @test M_env - 1 == 1//2

    @printf("Acceptance-rejection bridge: p=(1/2,1/4,1/4), q=uniform, M=3/2; thresholds a=(1,1/2,1/2); accept rate 1/M=2/3; accepted law (q a)/(1/M)=p; mean attempts M=3/2, rejections 1/2\n")
end
