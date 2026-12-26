# julia --startup-file=no experiments/variance_ratio_test.jl
# リターンの variance ratio (Lo-MacKinlay / 市場の効率性・平均回帰/モメンタム) の exact core。
# k 期累積リターンの分散を k×1期分散で規格化: VR(k)=Var(R_{t..t+k-1})/(k Var(R_t))。
# 独立・ランダムウォークなら VR=1。負の自己相関 (平均回帰, OU_mean_reversion.jl) で VR<1、
# 正の自己相関 (モメンタム) で VR>1。CRN/antithetic の負相関が和・差の分散を変えるのと
# 同じ共分散構造を、市場の時系列効率性検定へ輸入する。
# 注: pixel_signed_allocation_regret.jl の "variance ratio" は配分分散比で別概念。
using Test, Printf

# 2期・非重複: R1,R2 同一分布 Var=v, Cov=c。Var(R1+R2)=2v+2c。
# VR(2)=(2v+2c)/(2v)=1+c/v=1+rho。rho=c/v。
vr2(v, c) = (2v + 2c) / (2v)
vr2_rho(rho) = 1 + rho

@testset "Variance ratio: random walk =1, mean reversion <1, momentum >1" begin
    # iid Rademacher X1,X2 ∈{±1}, 各ペア確率 1/4: Var=1, Cov=0, S=X1+X2。
    pairs = [(-1,-1), (-1,1), (1,-1), (1,1)]
    probs = [1//4, 1//4, 1//4, 1//4]
    S_vals = [x1+x2 for (x1,x2) in pairs]
    @test S_vals == [-2, 0, 0, 2]
    es2 = sum(probs[i] * S_vals[i]^2 for i in eachindex(pairs))  # E[S^2], mean 0
    @test es2 == 2
    var_each = 1
    @test vr2(es2/2, 0) == 1            # Var(S)=2, k=2 -> 2/(2*1)=1
    @test vr2_rho(0) == 1

    # 自己相関 rho の exact Rational 検算 (v=1)。
    v = 1
    @test vr2(v, 0) == 1                # 独立
    @test vr2(v, -1//2) == 1//2         # 平均回帰/負相関
    @test vr2(v, 1//2) == 3//2          # モメンタム/正相関
    @test vr2(v, -1) == 0               # 完全負: 和が決定的 (antithetic)
    @test vr2(v, 1) == 2                # 完全正: 和の分散が 2 倍

    # rho∈[-1,1] で VR(2)∈[0,2]。
    for rho in (-1, -1//2, 0, 1//2, 1)
        @test 0 <= vr2_rho(rho) <= 2
    end

    # 共分散 c から直接: VR=1+c/v。
    @test vr2(4, -2) == 1 + (-2)/4      # v=4,c=-2,rho=-1/2 -> 1/2
    @test vr2(4, 2) == 3//2

    # 一般 k: VR(k)=1+2 sum_{j=1}^{k-1}(1-j/k) rho_j (Lo-MacKinlay)。
    # k=2 で j=1 のみ: 1+2(1-1/2)rho1 = 1+rho1。上の式と一致。
    k = 2
    rho1 = -1//2
    general_k2 = 1 + 2*(1 - 1/k)*rho1
    @test general_k2 == vr2_rho(rho1) == 1//2

    @printf("Variance ratio: iid Rademacher Var(S)=%s VR=1; rho=-1/2 mean-revert VR=%s (<1); rho=+1/2 momentum VR=%s (>1); perfect neg VR=0, pos VR=2\n",
            string(es2), string(vr2_rho(-1//2)), string(vr2_rho(1//2)))
end
