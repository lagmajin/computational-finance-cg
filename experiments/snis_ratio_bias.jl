# julia --startup-file=no experiments/snis_ratio_bias.jl
# Self-normalized importance sampling (SNIS) の有限標本比バイアス exact core。
# 非正規化重み w(x)=p_tilde(x)/q(x), 目標 mu = E_p[f] = (Σ p_tilde f)/(Σ p_tilde)。
# 既知 Z=Σ p_tilde なら (1/n Σ w_i f_i)/Z は不偏。Z 未知で
#   R_n = (Σ w_i f_i) / (Σ w_i)
# は比推定量となり有限 n で一般に biased (一致性はあるが E[R_n] != mu)。
using Test, Printf

function snis_mean_exact(p_tilde, f, q, n)
    # q が K 点の離散分布のときの全列挙 (toy)。小さい n 用。
    K = length(q)
    total = 0.0
    count = K^n
    for mask in 0:(count-1)
        prob = 1.0
        num = 0.0
        den = 0.0
        x = mask
        for _ in 1:n
            i = mod(x, K) + 1
            x = div(x, K)
            prob *= q[i]
            w = p_tilde[i] / q[i]
            num += w * f[i]
            den += w
        end
        total += prob * num / den
    end
    return total
end

@testset "SNIS ratio bias: finite-n bias, unbiased normalized IS when Z known" begin
    # 非正規化ターゲット p_tilde=(2,1), q=(1/2,1/2), f=(1,4), mu=2。
    p_tilde = (2, 1)
    f = (1, 4)
    q = (1//2, 1//2)
    Z = sum(p_tilde)
    mu = sum(p_tilde[k] * f[k] for k in eachindex(f)) // Z
    @test Z == 3
    @test mu == 2//1

    # Z 既知の通常の正規化 IS は不偏。
    is_mean = sum(q[k] * (p_tilde[k] / q[k]) * f[k] for k in eachindex(q)) // Z
    @test is_mean == mu

    # SNIS は ratio 推定量: 同じ重み w=(4,2) でも分母がランダムなので biased。
    # n=1: (f1+f2)/2 = 5/2, bias +1/2。
    @test snis_mean_exact(p_tilde, f, Float64.(collect(q)), 1) ≈ 5/2
    # n=2: 全4組 (1,1),(1,2),(2,1),(2,2) の ratio 平均 = 9/4, bias +1/4。
    @test snis_mean_exact(p_tilde, f, Float64.(collect(q)), 2) ≈ 9/4
    # n=3: 173/80, bias +13/80。
    @test snis_mean_exact(p_tilde, f, Float64.(collect(q)), 3) ≈ 173/80
    # n=4: 1187/560, bias +67/560。
    @test snis_mean_exact(p_tilde, f, Float64.(collect(q)), 4) ≈ 1187/560
    # n=5: 2815/1344, bias +127/1344。
    @test snis_mean_exact(p_tilde, f, Float64.(collect(q)), 5) ≈ 2815/1344

    # 直接の有理数確認 (n=1,2): 分母ランダム性がバイアス源。
    w = (p_tilde[1]//q[1], p_tilde[2]//q[2])
    @test w == (4//1, 2//1)
    @test (q[1]*f[1] + q[2]*f[2]) == 5//2                         # n=1
    @test (1//4)*(w[1]*f[1]+w[1]*f[1])//(w[1]+w[1]) +
          (1//4)*(w[1]*f[1]+w[2]*f[2])//(w[1]+w[2]) +
          (1//4)*(w[2]*f[2]+w[1]*f[1])//(w[2]+w[1]) +
          (1//4)*(w[2]*f[2]+w[2]*f[2])//(w[2]+w[2]) == 9//4       # n=2

    # バイアスは縮むが有限 n では 0 でない (O(1/n) 的に減衰する toy)。
    b1 = 5//2 - 2
    b2 = 9//4 - 2
    b3 = 173//80 - 2
    b4 = 1187//560 - 2
    @test b1 == 1//2
    @test b2 == 1//4
    @test b3 == 13//80
    @test b4 == 67//560
    @test b1 > b2 > b3 > b4 > 0

    @printf("SNIS ratio bias: mu=%s known-Z IS unbiased; SNIS mean n=1:%.4f n=2:%.4f n=3:%.4f n=4:%.4f (bias shrinks, stays >0)\n",
            string(mu),
            snis_mean_exact(p_tilde, f, Float64.(collect(q)), 1),
            snis_mean_exact(p_tilde, f, Float64.(collect(q)), 2),
            snis_mean_exact(p_tilde, f, Float64.(collect(q)), 3),
            snis_mean_exact(p_tilde, f, Float64.(collect(q)), 4))
end
