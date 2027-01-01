# julia --startup-file=no experiments/photon_bandwidth_progressive_bridge.jl
# FE->CG 橋渡し (バイアス-分散・非パラメトリック推定): 最適カーネル帯域幅と progressive photon の半径スケジュール。
#
# photon_kernel_bias_variance_bridge は固定 (r,N) の box カーネルの bias/variance を求めた。ここでは
# その帯域幅 h を最適化し、収束レートを出し、progressive photon mapping の半径縮小則と接続する。
#
# 標準的な 2 次カーネル/KDE の漸近 MSE (d 次元):
#   MSE(h) = a h^4 + b/(N h^d)   (第1項=二乗バイアス, 第2項=分散)。
#   最適条件 4a h^(d+4) = d b/N -> h* = (d b/(4aN))^(1/(d+4))。
#   最適点で bias^2 / variance = d/4,  h* ~ N^-1/(d+4),  MSE* ~ N^-4/(d+4)。
#   例 d=1: h*~N^-1/5, MSE~N^-4/5; d=2: h*~N^-1/6, MSE~N^-2/3。
#
# Progressive photon mapping の理想化された半径漸化式 (1 新規光子/段階):
#   r_{k+1}^2 = r_k^2 (k+α)/(k+1),  r_1=1。
#   積は r_k^2 = Γ(k+α)/(Γ(1+α) Γ(k+1)) ~ C k^(α-1),  ゆえ r_k ~ k^-(1-α)/2。
#   bias^2 ~ r^4 ~ k^-2(1-α),  variance ~ 1/(k r^d) ~ k^[-1 + d(1-α)/2]。
#   両者の指数を等しくすると 1-α* = 2/(d+4), α*=(d+2)/(d+4)。
#   表面光子 d=2 で α*=2/3 (PPM で有名な値)、このとき r_k ~ k^-1/(d+4) で静的 KDE の最適帯域と同じ、
#   MSE ~ k^-4/(d+4) (d=2 で k^-2/3)。
# 接続: photon_kernel_bias_variance (固定 r,N)・kernel density/nonparametric stats・
#       バイアス-分散トレードオフ・weight_clipping_bias_variance。FE のカーネル平滑化/最適帯域と同型。
using Test, Printf

mse(h, a, b, d, N) = a*h^4 + b/(N*h^d)
hstar(d, b, a, N) = (d*b/(4*a*N))^(1/(d+4))

# 指数 (Rational exact)。
h_exp(d::Int) = -1//(d+4)
mse_exp(d::Int) = -4//(d+4)
alpha_star(d::Int) = (d+2)//(d+4)
bias2_exp(α::Rational) = 2*(α-1)
var_exp(α::Rational, d::Int) = -1 + d*(1-α)/2

# 半径漸化式 (小 k は Rational exact)。
function radius_schedule_exact(α::Rational, K::Int)
    q = Vector{Rational{Int}}(undef, K)
    q[1] = 1
    for k in 1:(K-1)
        q[k+1] = q[k] * (k + α)/(k+1)
    end
    return q
end

# 大 k 用 Float 版: r_k^2 を返す。
function r2_at(α::Real, K::Int)
    q = 1.0
    for k in 1:(K-1)
        q *= (k + α)/(k+1)
    end
    return q
end

@testset "Optimal kernel bandwidth and progressive photon radius schedule" begin
    # ---- Part A: 帯域幅最適化 (d=1, a=b=1) ----
    h = hstar(1, 1, 1, 1)
    @test h ≈ (1/4)^(1/5) atol=1e-12
    # 最適条件 4 a h^4 = d b/(N h^d) と項の比 bias^2/var = d/4。
    @test 4*1*h^4 ≈ 1/(1*h^1) atol=1e-10
    bias2 = h^4; var = 1/h
    @test bias2/var ≈ 1/4 atol=1e-10
    # グリッド探索でも h* が最小。
    grid = 0.3:0.001:1.5
    vals = [mse(x, 1, 1, 1, 1) for x in grid]
    _, idx = findmin(vals)
    @test abs(grid[idx] - h) < 0.002
    @test mse(h,1,1,1,1) < mse(0.6,1,1,1,1)
    @test mse(h,1,1,1,1) < mse(1.0,1,1,1,1)

    # レート比 (d=1): N を 32=2^5 にすると h は 1/2、MSE は 1/16。
    h32 = hstar(1,1,1,32)
    @test h32/h ≈ 32^(-1/5) atol=1e-12
    @test h32/h ≈ 0.5 atol=1e-12
    mse_ratio = mse(hstar(1,1,1,32),1,1,1,32)/mse(h,1,1,1,1)
    @test mse_ratio ≈ 32^(-4/5) atol=1e-10
    @test mse_ratio ≈ 1/16 atol=1e-10

    # 一般指数と α*。
    @test h_exp(1) == -1//5 && mse_exp(1) == -4//5
    @test h_exp(2) == -1//6 && mse_exp(2) == -2//3
    @test alpha_star(2) == 2//3
    @test alpha_star(3) == 5//7
    @test alpha_star(1) == 3//5

    # ---- Part B: progressive 半径漸化式 (α=2/3) の exact 積 ----
    α = 2//3
    q = radius_schedule_exact(α, 5)
    @test q[1] == 1
    @test q[2] == 5//6
    @test q[3] == 20//27
    @test q[4] == 55//81
    @test q[5] == 154//243

    # α* で bias^2 と variance の指数が一致 (d=2,3)。
    for d in (2, 3)
        a = alpha_star(d)
        @test bias2_exp(a) == var_exp(a, d)
        @test bias2_exp(a) == mse_exp(d)
    end
    # d=2, α=2/3 の具体指数: bias^2 ~ k^-2/3, var ~ k^-2/3。
    @test bias2_exp(2//3) == -2//3
    @test var_exp(2//3, 2) == -2//3

    # 大 k の漸近指数: r_k^2 ~ k^(α-1) = k^-1/3 (α=2/3)。k を 16 倍して q 比 ≈ 16^-1/3。
    q1 = r2_at(2/3, 10_000)
    q2 = r2_at(2/3, 160_000)
    ratio = q2/q1
    @test ratio ≈ 16^(-1/3) rtol=0.02
    slope = log(ratio)/log(16)
    @test slope ≈ (2/3 - 1) atol=0.01          # α-1 = -1/3
    # 半径 r は k^-1/6 (d=2 の最適帯域 k^-1/(d+4))。
    @test sqrt(ratio) ≈ 16^(-1/6) rtol=0.02

    @printf("Bandwidth/PPM bridge: d=1 h*=%.5f (h~N^-1/5, MSE~N^-4/5); PPM alpha*=2/3 for d=2, r_k~k^-1/6, q(160k)/q(10k)=%.4f vs 16^-1/3=%.4f\n",
            h, ratio, 16^(-1/3))
end
