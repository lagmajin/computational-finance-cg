# julia --startup-file=no experiments/rr_path_variance_ess_bridge.jl
# FE->CG 橋渡し (効率編): ロシアンルーレット経路推定量の分散・期待経路長・ESS exact core。
#
# light_path_rr_bridge.jl で RR 付き経路スコア C の平均 E[C]=hΣρ^t (q によらず不偏) を示した。
# ここでは二次モーメント E[C^2] を RR 分岐木の漸化式で exact に求め Var=E2-μ^2 を計算する。
# 生存 q を下げると早期打ち切りで期待経路長 E[L]=Σ q^t は短くなるが、生存経路の throughput に
# 1/q 補償が効いて分散は増える (IS の尤度比重みと同じ)。これは Kish/IS ESS
# (ess=(Σw)^2/Σw^2, kish_ess_weight_degeneracy / is_ess_identity) の重み集中・Wald/optional
# stopping の分散側面であり、CG パストレーシングの RR 生存確率チューニング (経路コスト vs 分散)
# と同じトレードオフ。q=1 (RR なし・重み1) なら決定論経路和で分散 0・経路長 N。
using Test, Printf

path_sum(h, rho, N) = sum((h*rho^t) for t in 0:N-1; init=0//1)
expected_length(N, q) = sum(q^t for t in 0:N-1; init=0//1)

# RR 経路スコアの二次モーメント E[C^2] at (t,W)。一次モーメントは q が打ち消して hWΣρ^s。
function rr_second_moment(N, q, rho, h)
    function E1(t, W)
        return h*W*sum(rho^s for s in 0:(N-1-t); init=0//1)
    end
    function M2(t, W)
        m = h*W
        if t == N-1
            return m*m                                  # 強制終了: スコア m のみ
        end
        Wnext = W*rho/q                                 # 生存時の albedo*1/q 補償 throughput
        e1next = E1(t+1, Wnext)
        m2next = M2(t+1, Wnext)
        # 終了 (1-q): 未来0で m^2。生存 q: (m+F)^2 = m^2+2m E[F]+E[F^2]。
        return m*m + q*(2*m*e1next + m2next)
    end
    return M2(0, 1//1)
end

rr_variance(N, q, rho, h) = rr_second_moment(N, q, rho, h) - path_sum(h, rho, N)^2

@testset "FE->CG bridge: RR path variance, weight compensation, and cost tradeoff" begin
    rho, h = 1//2, 1//1

    # 平均は q によらず有限経路和 (light_path_rr_bridge と同じ)。
    for q in (1//2, 3//4, 1//1)
        @test rr_second_moment(4, q, rho, h) - rr_variance(4, q, rho, h) == path_sum(h, rho, 4)^2
    end

    # N=2 の閉形式 Var = h^2 rho^2 (1-q)/q を exact 検証 (二次モーメント漸化式の検算)。
    @test rr_variance(2, 1//2, rho, h) == 1//4     # h²ρ²=1/4, (1-q)/q=1
    @test rr_variance(2, 3//4, rho, h) == 1//12    # (1/4)*(1/3)
    @test rr_variance(2, 1//1, rho, h) == 0

    # 生存 q を下げるほど 1/q 重みが効いて分散増加; q=1 で分散 0 (決定論フル経路)。
    @test rr_variance(4, 1//2, rho, h) > rr_variance(4, 3//4, rho, h)
    @test rr_variance(4, 3//4, rho, h) > rr_variance(4, 1//1, rho, h)
    @test rr_variance(4, 1//1, rho, h) == 0

    # コスト側: q を下げると早期打ち切りで期待経路長 E[L]=Σq^t は短くなる。
    @test expected_length(4, 1//2) == 15//8       # 1+1/2+1/4+1/8
    @test expected_length(4, 1//1) == 4
    @test expected_length(4, 1//2) < expected_length(4, 3//4)
    @test expected_length(4, 3//4) < 4

    @printf("RR efficiency bridge: N=4 rho=1/2, Var q=1/2 %s > q=3/4 %s > q=1 %s; expected length q=1/2 %s < q=1 %s (variance-cost / ESS tradeoff)\n",
            string(rr_variance(4,1//2,rho,h)), string(rr_variance(4,3//4,rho,h)),
            string(rr_variance(4,1//1,rho,h)), string(expected_length(4,1//2)),
            string(expected_length(4,1//1)))
end
