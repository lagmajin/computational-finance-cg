# julia --startup-file=no experiments/mm1_queue.jl
# M/M/1 待ち行列 (定常状態) の exact core。
# 到着率 λ < 処理率 μ, 利用率 ρ=λ/μ。定常客数 π_n=(1-ρ)ρ^n (幾何),
# 平均システム内客数 L=ρ/(1-ρ), 平均滞在 W=1/(μ-λ), で Little L=λW。
# memoryless_survival_hazard / Wald / Little's law (littles_law_throughput.jl) の
# 待ち行列・更新スレッドを、出生-死亡定常分布と平均待ち時間へ接続する。
using Test, Printf

rho_mm1(lam, mu) = lam / mu
pi0_mm1(lam, mu) = 1 - rho_mm1(lam, mu)          # 空状態確率 = 1-ρ = サーバ遊休率
L_mm1(lam, mu) = rho_mm1(lam, mu) / (1 - rho_mm1(lam, mu))  # 平均 WIP (サービス中含む)
W_mm1(lam, mu) = 1 / (mu - lam)                  # 平均システム滞在時間

@testset "M/M/1 steady state: geometric queue, L=lambda W" begin
    # λ=1, μ=2: ρ=1/2, π0=1/2, L=1, W=1, L=λW。
    lam, mu = 1//1, 2//1
    rho = rho_mm1(lam, mu)
    @test rho == 1//2
    @test pi0_mm1(lam, mu) == 1//2
    @test L_mm1(lam, mu) == 1
    @test W_mm1(lam, mu) == 1
    @test L_mm1(lam, mu) == lam * W_mm1(lam, mu)

    # λ=3, μ=4: ρ=3/4, π0=1/4, L=3, W=1。
    lam2, mu2 = 3//1, 4//1
    @test rho_mm1(lam2, mu2) == 3//4
    @test pi0_mm1(lam2, mu2) == 1//4
    @test L_mm1(lam2, mu2) == 3
    @test W_mm1(lam2, mu2) == 1
    @test L_mm1(lam2, mu2) == lam2 * W_mm1(lam2, mu2)

    # 利用率 ρ が 1 に近づくほど L は急増 (混雑・飽和)。
    @test L_mm1(3//4*4//1, 4//1) == 3            # ρ=3/4 -> 3
    @test L_mm1(1//2, 1//1) < L_mm1(3//4, 1//1)
    @test L_mm1(3//4, 1//1) < L_mm1(7//8, 1//1)

    # 安定条件 λ<μ (ρ<1)。ρ=1 では定常分布なし (発散) で、この式は適用外。
    @test lam < mu
    @test rho < 1

    # Little の法則との一貫: L=λW が全例で成立。
    for (l, m) in ((1//1,2//1), (3//1,4//1), (1//2,1//1), (7//2,4//1))
        @test L_mm1(l, m) == l * W_mm1(l, m)
    end

    @printf("M/M/1: lambda=%s mu=%s rho=%s pi0=%s L=%s W=%s (L=lambda W); rho=3/4 -> L=3, saturation as rho->1\n",
            string(lam2), string(mu2), string(rho_mm1(lam2,mu2)),
            string(pi0_mm1(lam2,mu2)), string(L_mm1(lam2,mu2)), string(W_mm1(lam2,mu2)))
end
