# julia --startup-file=no experiments/american_martingale_dual.jl
# アメリカン・オプションのマルチンゲール双対上界 (Rogers/Haugh-Kogan 型) の exact core。
# optimal_stopping_american.jl の primal DP (Snell 包絡) に対する上界側。
# 任意のマルチンゲール M (M0=0) で V0 <= E[max_t (beta^t g(S_t) - M_t)]。
# 最適停止値の Doob マルチンゲールを入れるとギャップ 0 でタイト。
using Test, Printf

put_payoff(s, K) = max(K - s, 0)

@testset "American option martingale dual upper bound (Rogers/Haugh-Kogan toy)" begin
    # optimal_stopping_american.jl と同じモデル: S0=0, K=2, u/d=+1/-1, p=0.5, beta=0.9, T=2
    beta = 9//10
    K = 2
    g = s -> put_payoff(s, K)

    # パス (確率 1/4): uu, ud, du, dd
    paths = (
        (0,  1,  2),   # uu
        (0,  1,  0),   # ud
        (0, -1,  0),   # du
        (0, -1, -2),   # dd
    )
    probs = (1//4, 1//4, 1//4, 1//4)

    # Primal (Snell envelope) の値: optimal_stopping_american.jl と一致。
    V0 = 2//1
    V1u = 1//1    # up で即行使
    V1d = 3//1    # down で継続
    V2uu = 0//1; V2ud = 2//1; V2du = 2//1; V2dd = 4//1

    # Doob martingale of discounted Snell envelope V_t.
    # M_0 = 0, M_t - M_{t-1} = beta^t * V_t - E[beta^t * V_t | F_{t-1}].
    M0 = 0//1
    M1u = beta*V1u - beta*(V1u + V1d)//2          # = 9/10 - 18/10 = -9/10
    M1d = beta*V1d - beta*(V1u + V1d)//2          # = 27/10 - 18/10 =  9/10
    @test M1u == -9//10
    @test M1d ==  9//10
    @test (M1u + M1d)//2 == M0                    # martingale

    # t=2 increments from up-node: E[beta^2*V2|u] = beta^2*(V2uu+V2ud)/2 = 81/100
    cond_u = beta^2 * (V2uu + V2ud) // 2
    cond_d = beta^2 * (V2du + V2dd) // 2
    @test cond_u == 81//100
    @test cond_d == 243//100
    M2uu = M1u + beta^2*V2uu - cond_u             # -9/10 + 0 - 81/100 = -171/100
    M2ud = M1u + beta^2*V2ud - cond_u             # -9/10 + 81/50 - 81/100 = -9/100
    M2du = M1d + beta^2*V2du - cond_d             #  9/10 + 81/50 - 243/100 = 9/100
    M2dd = M1d + beta^2*V2dd - cond_d             #  9/10 + 81/25 - 243/100 = 171/100
    @test M2uu == -171//100
    @test M2ud ==  -9//100
    @test M2du ==   9//100
    @test M2dd == 171//100
    @test (M2uu + M2ud)//2 == M1u                 # martingale
    @test (M2du + M2dd)//2 == M1d                 # martingale

    Mopt = (
        (M0, M1u, M2uu),
        (M0, M1u, M2ud),
        (M0, M1d, M2du),
        (M0, M1d, M2dd),
    )

    # pathwise dual objective values under optimal martingale: all = 2 (=V0), gap 0.
    function path_max(pathS, pathM)
        return maximum(beta^t * g(pathS[t+1]) - pathM[t+1] for t in 0:(length(pathS)-1))
    end
    @test path_max(paths[1], Mopt[1]) == 2//1
    @test path_max(paths[2], Mopt[2]) == 2//1
    @test path_max(paths[3], Mopt[3]) == 2//1
    @test path_max(paths[4], Mopt[4]) == 2//1
    ub_opt = sum(probs[i] * path_max(paths[i], Mopt[i]) for i in 1:4)
    @test ub_opt == V0

    # ゼロ・マルチンゲール: 上界は pathwise max discounted payoff の期待 497/200 (>V0)。
    Mzero = ((0,0,0),(0,0,0),(0,0,0),(0,0,0))
    ub_zero = sum(probs[i] * path_max(paths[i], Mzero[i]) for i in 1:4)
    @test ub_zero == 497//200
    @test ub_zero > V0

    # 別のマルチンゲール: 上界は緩いが依然として V0 以上 (211/100)。
    Mother = ((0,-1//2,-1),(0,-1//2,0),(0,1//2,0),(0,1//2,1))
    # martingale check
    @test ((-1//2) + (1//2))//2 == 0
    @test ((-1) + 0)//2 == -1//2
    @test (0 + 1)//2 == 1//2
    ub_other = sum(probs[i] * path_max(paths[i], Mother[i]) for i in 1:4)
    @test ub_other == 211//100
    @test ub_other > V0

    @printf("American dual: primal V0=%s, Doob-martingale UB=%s (gap 0), zero-martingale UB=%s, other UB=%s\n",
            string(V0), string(ub_opt), string(ub_zero), string(ub_other))
end
