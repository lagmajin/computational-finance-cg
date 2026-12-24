# julia --startup-file=no experiments/rn_derivative_is.jl
# 測度変化/リスク中立測度の Radon-Nikodym 微分と IS の統一。
# 離散 outcome k: 実測度 p, サンプリング測度 q>0。RN 微分 dP/dQ = p_k/q_k = IS 重み。
using Test, Printf

@testset "Radon-Nikodym derivative and measure-change IS" begin
    p = (1//2, 1//4, 1//4)
    q = (1//3, 1//3, 1//3)
    f = (1, 2, 3)
    K = length(p)

    W = [p[k]/q[k] for k in 1:K]
    @test W == [3//2, 3//4, 3//4]

    # E_Q[dP/dQ] = 1 (RN 微分の平均)。
    @test sum(q[k]*W[k] for k in 1:K) == 1
    # IS 不偏性: E_Q[W f] = E_P[f]。
    is_mean = sum(q[k]*W[k]*f[k] for k in 1:K)
    p_mean = sum(p[k]*f[k] for k in 1:K)
    @test is_mean == p_mean == 7//4

    # 二次モーメントと χ^2 ダイバージェンス: Var_Q(W) = E_Q[W^2]-1 = chi2(P||Q)。
    e_w2 = sum(q[k]*W[k]^2 for k in 1:K)
    @test e_w2 == 9//8
    chi2 = sum((p[k]-q[k])^2/q[k] for k in 1:K)
    @test chi2 == 1//8
    @test e_w2 - 1 == chi2

    # q=p なら RN 微分は全 outcome で 1、χ^2=0。
    qid = p
    Wid = [p[k]/qid[k] for k in 1:K]
    @test all(==(1), Wid)
    @test sum((p[k]-qid[k])^2/qid[k] for k in 1:K) == 0

    @printf("E_Q[dP/dQ]=1, E_Q[W f]=E_P[f]=%s, Var_Q(W)=chi2=%s\n",
            string(p_mean), string(chi2))
end
