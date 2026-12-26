# julia --startup-file=no experiments/metropolis_hastings_detailed_balance.jl
# Metropolis-Hastings の詳細釣り合い (detailed balance) と受理確率の exact core。
# 独立サンプル MC/IS/e-process とは別の「依存サンプル・マルコフ連鎖」族で、
# レンダリングの Metropolis Light Transport (Veach) の中核アルゴリズム。金融でも
# MCMC は信用リスク/事後分布・非共役モデルの標準エンジン (Beta-Binomial 共役の一般化先)。
# 離散 2 状態で対称提案と非対称 (Hastings 補正) 提案の両方を厳密 Rational 検算する。
using Test, Printf

# MH 受理確率 α(i→j)=min(1, π_j q(j→i)/(π_i q(i→j)))。全て Rational。
function mh_accept(pi_i, pi_j, q_ij, q_ji)
    ratio = (pi_j * q_ji) / (pi_i * q_ij)
    return min(1//1, ratio)
end

# 定常分布 π の下での遷移フロー π_i q(i→j) α(i→j) (詳細釣り合いの両辺)。
flow(pi_i, q_ij, alpha_ij) = pi_i * q_ij * alpha_ij

@testset "Metropolis-Hastings detailed balance and stationarity" begin
    # 1) 対称提案 q12=q21=1 (毎回他状態を提案)。π=(3/4,1/4)。
    p1, p2 = 3//4, 1//4
    q12 = q21 = 1//1
    a12 = mh_accept(p1, p2, q12, q21)  # 1→2: min(1, (1/4)/(3/4))=1/3
    a21 = mh_accept(p2, p1, q21, q12)  # 2→1: min(1, (3/4)/(1/4))=1
    @test a12 == 1//3
    @test a21 == 1
    @test 0 <= a12 <= 1 && 0 <= a21 <= 1

    # 詳細釣り合い: π1 q12 α12 = π2 q21 α21。
    f12 = flow(p1, q12, a12)
    f21 = flow(p2, q21, a21)
    @test f12 == f21
    @test f12 == 1//4

    # 遷移行列 P (対称提案なので Pij=αij, 自己遷移は 1-α)。
    P12, P21 = a12, a21
    P11, P22 = 1 - a12, 1 - a21
    @test P11 == 2//3
    @test P22 == 0
    # πP=π (定常)。
    new_p1 = p1*P11 + p2*P21
    new_p2 = p1*P12 + p2*P22
    @test new_p1 == p1
    @test new_p2 == p2

    # 2) 非対称独立提案 q(i→j)=g(j): g=(2/3,1/3)。Hastings 補正が効く。
    g1, g2 = 2//3, 1//3
    q_12, q_21 = g2, g1   # 1→2 は提案分布の状態2確率 g2、2→1 は g1
    b12 = mh_accept(p1, p2, q_12, q_21)
    b21 = mh_accept(p2, p1, q_21, q_12)
    # α12=min(1, π2 g1/(π1 g2)) = (1/6)/(1/4)=2/3; α21=min(1, (1/4)/(1/6))=1。
    @test b12 == 2//3
    @test b21 == 1

    # 詳細釣り合いは「提案確率込み」で成立: π1 q12 α12 = π2 q21 α21。
    fb12 = flow(p1, q_12, b12)
    fb21 = flow(p2, q_21, b21)
    @test fb12 == fb21
    @test fb12 == 1//6

    # 実遷移 Pij=qij αij でも π1 P12 = π2 P21。
    @test p1*(q_12*b12) == p2*(q_21*b21)

    # 3) 受理されやすい方向: π_j q(j→i) >= π_i q(i→j) なら α=1 (常に受理)。
    @test mh_accept(p2, p1, q21, q12) == 1          # 対称: 低 π 状態から高 π へは 1
    @test mh_accept(1//2, 1//2, 1//1, 1//1) == 1    # 同じなら 1
    # 同じ π・対称提案なら両方向 α=1 で詳細釣り合い。
    @test mh_accept(1//2, 1//2, 1//1, 1//1) == 1

    # 4) 様々な π で対称 2-state の詳細釣り合いと定常を exact 確認。
    for (r1, r2) in ((1//2,1//2), (4//5,1//5), (9//10,1//10), (2//3,1//3))
        c12 = mh_accept(r1, r2, 1//1, 1//1)
        c21 = mh_accept(r2, r1, 1//1, 1//1)
        @test flow(r1, 1//1, c12) == flow(r2, 1//1, c21)
        # min 構造: 少なくとも片方向は 1、他方は min(1, 比)。
        @test (c12 == 1 || c21 == 1)
        @test 0 < c12 <= 1 && 0 < c21 <= 1
    end

    @printf("MH detailed balance: symmetric pi=(3/4,1/4) alpha12=%s alpha21=%s flow=%s; asymmetric g=(2/3,1/3) alpha12=%s flow=%s (Hastings correction); piP=pi\n",
            string(a12), string(a21), string(f12), string(b12), string(fb12))
end
