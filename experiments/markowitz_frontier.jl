# julia --startup-file=no experiments/markowitz_frontier.jl
# Markowitz 平均-分散フロンティア / 最小分散配分 / タンジェンシー Sharpe の exact core。
# 金融工学の古典的ポートフォリオ理論を、MC/CG の予算・サンプル配分問題への接続として固定する。
# hedge_ratio_basis_risk.jl / control_variate_linear.jl の最適 beta=Cov/Var 代数と共通するが、
# ここは期待リターン μ とリスク σ² のトレードオフ、効率フロンティア、安全資産 rf と
# 最大 Sharpe のタンジェンシー、two-fund separation を扱う (それらには無い μ/rf/Sharpe)。
# Neyman 配分 (neyman_optimal_allocation.jl) が分散+コストのサンプル配分なら、こちらは
# リターン/リスクの資産配分の古典形。
using Test, Printf

# 2 リスク資産: 平均 μ1,μ2、分散 s1,s2、共分散 c12。資産1 の重み w (資産2=1-w)。
port_mean(w, μ1, μ2) = w*μ1 + (1-w)*μ2
port_var(w, s1, s2, c12) = w^2*s1 + (1-w)^2*s2 + 2*w*(1-w)*c12

# 最小分散重み (dσ²/dw=0): w_min=(s2-c12)/(s1+s2-2c12)。
min_var_weight(s1, s2, c12) = (s2 - c12) / (s1 + s2 - 2*c12)

# 安全資産 rf とタンジェンシー: Σ^{-1}(μ-rf) を相対正規化したリスク資産重み。
function tangency_weights(μ1, μ2, s1, s2, c12, rf)
    e1, e2 = μ1 - rf, μ2 - rf
    D = s1*s2 - c12^2
    a1 = (s2*e1 - c12*e2) / D
    a2 = (s1*e2 - c12*e1) / D
    return a1/(a1+a2), a2/(a1+a2)
end

sharpe(w, μ1, μ2, s1, s2, c12, rf) =
    (port_mean(w, μ1, μ2) - rf) / sqrt(port_var(w, s1, s2, c12))

@testset "Markowitz min-variance frontier and tangency Sharpe" begin
    # 厳密 Rational toy: μ1=3, μ2=1, σ1²=4, σ2²=1, 相関 0 (c12=0), rf=1/2。
    # 全パラメータを Rational にして Int/Int の `/` が Float になるのを避け、exact 比較する。
    μ1, μ2 = 3//1, 1//1
    s1, s2, c12, rf = 4//1, 1//1, 0//1, 1//2

    # ポートフォリオ平均/分散の式 (Rational)。
    @test port_mean(0, μ1, μ2) == 1
    @test port_mean(1, μ1, μ2) == 3
    @test port_mean(1//2, μ1, μ2) == 2
    @test port_var(0, s1, s2, c12) == 1
    @test port_var(1, s1, s2, c12) == 4
    @test port_var(1//2, s1, s2, c12) == 5//4  # w²*4 + (1-w)²*1 = 1 + 1/4

    # 最小分散重み w*=1/5。FOC (10w-2=0)、二次導関数 10>0 (凸)。
    wmin = min_var_weight(s1, s2, c12)
    @test wmin == 1//5
    @test 10*wmin - 2 == 0
    @test port_var(wmin, s1, s2, c12) == 4//5
    @test port_mean(wmin, μ1, μ2) == 7//5
    # 分散 4/5 < 両資産の分散 1,4: 非相関の分散効果で最小リスク資産単独より低リスク。
    @test port_var(wmin, s1, s2, c12) < s2 < s1

    # タンジェンシー重み (5/9, 4/9)。
    w1t, w2t = tangency_weights(μ1, μ2, s1, s2, c12, rf)
    @test w1t == 5//9
    @test w2t == 4//9
    @test w1t + w2t == 1

    # 最大 Sharpe は sqrt(eᵀΣ^{-1}e)=sqrt(29/16)=sqrt29/4 (Float 参照)。
    sharpe_t = sharpe(Float64(w1t), μ1, μ2, s1, s2, c12, Float64(rf))
    @test isapprox(sharpe_t, sqrt(29)/4; atol=1e-9)

    # グリッドでもタンジェンシー近傍が最大 Sharpe。端点より高い。
    ws = 0.0:0.005:1.0
    smax, w_at = maximum(((sharpe(Float64(w), μ1, μ2, s1, s2, c12, Float64(rf)), w) for w in ws))
    @test isapprox(w_at, Float64(w1t); atol=0.01)
    @test smax <= sharpe_t + 1e-9
    @test sharpe_t > sharpe(0.0, μ1, μ2, s1, s2, c12, Float64(rf))  # 資産2 単独
    @test sharpe_t > sharpe(1.0, μ1, μ2, s1, s2, c12, Float64(rf))  # 資産1 単独

    # 共分散があると最小分散重み・フロンティアは変わる (c12>0 で分散効果は弱まる方向)。
    wmin_c = min_var_weight(4//1, 1//1, 1//1)  # c12=1 (rho=1/2)
    @test wmin_c == 0
    @test port_var(0//1, 4//1, 1//1, 1//1) == 1
    # c12=σ2² では資産1 を混ぜる分散低減が w=0 で消える例。
    @test min_var_weight(4//1, 1//1, 0//1) == 1//5

    @printf("Markowitz: min-var w=%s mean=%.3f var=%.3f (< asset2 var=1); tangency w=(%s,%s) Sharpe=%.4f=sqrt29/4; grid max at w=%.3f\n",
            string(wmin), Float64(port_mean(wmin,μ1,μ2)), Float64(port_var(wmin,s1,s2,c12)),
            string(w1t), string(w2t), sharpe_t, w_at)
end
