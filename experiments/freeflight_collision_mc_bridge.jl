# julia --startup-file=no experiments/freeflight_collision_mc_bridge.jl
# FE->CG 橋渡し (自由飛行 MC 編): 体積レンダリングの collision/free-flight estimator の
# 種固定 Monte Carlo 収束と、FE の完全 IS/ゼロ分散・尤度比の対応 exact/数値 core。
#
# 解析バックボーン volume_freeflight_feynman_kac_bridge.jl (Beer-Lambert/体積積分) に対し、
# 実際の自由飛行距離 X=-log(U)/sigma ~ Exp(sigma) をサンプリングする。一様光源 h・消滅 σ・
# レイ長 D の体積積分 I_D=∫_0^D h e^{-σx} dx を、自由飛行 pdf p(x)=σ e^{-σx}=σ T(x) で
# IS サンプリングすると、collision estimator は
#   score = (X<D) ? h T(X)/p(X) : 0 = (X<D) ? h/σ : 0
# (T/p=1/σ の尤度比相殺)。p_hit=1-e^{-σD}, E[score]=(h/σ)p_hit=h(1-e^{-σD})/σ=I_D。
# Var=(h/σ)^2 p_hit(1-p_hit)。D→∞ で p_hit→1, score は常に h/σ, 分散 0 = 透過率比例提案
# (ゼロ分散/最適 IS, zero_variance_is / esscher)。離散 RR 経路の rr_path_mc_convergence の
# 連続・体積版で、exponential_race / memoryless_survival_hazard の自由飛行と Wald/停止時刻、
# RN/IS 尤度比を CG 体積パストレーシングに橋渡しする。
using Test, Printf, Random

# 1 本の自由飛行 collision 経路をサンプリング (逆変換 Exp: X=-log U/σ)。
function freeflight_collision_sample(rng; sigma, h, D)
    u = rand(rng)
    X = -log(u)/sigma                 # P(X>x)=e^{-σx} の自由飛行距離 (log(0)=-Inf も X=Inf で安全側)
    if X < D
        return h/sigma                # レイ内で相互作用: T/p = e^{-σX}/(σe^{-σX}) = 1/σ
    else
        return 0.0                    # レイ終端まで無衝突
    end
end

@testset "FE->CG bridge: free-flight collision MC converges to analytic IS mean and var" begin
    sigma, h, D = 2.0, 1.0, 1.0

    # 解析基準 (Float64, 決定論): Beer-Lambert 透過率, 命中確率, 体積輝度, collision 分散。
    eD = exp(-sigma*D)
    p_hit = 1 - eD
    c = h/sigma
    L_D = c*p_hit                     # h(1-e^{-σD})/σ
    var_exact = c*c * p_hit*(1-p_hit)

    @test isapprox(eD, 0.1353352832366127; atol=1e-12)
    @test isapprox(p_hit, 0.864664716763373; atol=1e-12)
    @test isapprox(L_D, 0.4323323583816936; atol=1e-10)
    @test isapprox(var_exact, L_D*(c - L_D); atol=1e-12)  # {0,c} Bernoulli: Var = mean*(c-mean) = c^2 q(1-q)
    # 無限媒体 D→∞: p_hit→1, 提案 pdf=σT と LR T/p=1/σ が一定で score=h/σ, 分散 0
    # (= 透過率比例の完全/ゼロ分散 IS, zero_variance_is の理想)。有限 D の c=h/σ=0.5。
    @test isapprox(c, 0.5; atol=1e-12)

    # 種固定・大 N の MC 収束 (実 collision estimator)。
    rng = MersenneTwister(20261226)
    Npaths = 300_000
    s = [freeflight_collision_sample(rng; sigma=sigma, h=h, D=D) for _ in 1:Npaths]
    m = sum(s)/length(s)
    v = sum((x-m)^2 for x in s)/(length(s)-1)
    se = sqrt(v/length(s))

    @test abs(m - L_D) < 0.01                 # ~32 MC SE (SE≈0.00031)
    @test abs(v - var_exact) < 0.005          # 大 N で十分タイトな緩い閾値
    @printf("Free-flight collision MC: mean=%.5f (exact %.5f), var=%.5f (exact %.5f), SE=%.5f, N=%d, p_hit=%.4f, score {0, %.2f}\n",
            m, L_D, v, var_exact, se, Npaths, p_hit, c)

    # 有限レイは {0,h/σ} の Bernoulli 的 IS 推定量; 平均は体積積分, 分散は q(1-q)。
    @test 0 < m < c
    @test v > 0
end
