# julia --startup-file=no experiments/poisson_thinning_superposition.jl
# Poisson 過程の分割 (thinning) と合成 (superposition) の exact rate/moment core。
# 独立 Poisson(λ1),Poisson(λ2) の合流は Poisson(λ1+λ2)。
# Poisson(λ) の各事象を独立確率 p で A 側へ分割すると N_A~Poisson(λp), N_B~Poisson(λ(1-p)),
# 両者は独立。条件付き N=n で N_A|N=n ~ Binomial(n,p)。
# M/M/1 到着 (mm1_queue.jl)・独立 MLMC ヒット/到着ストリームの合流・希少事象分割
# (tail_floor.jl, path splitting)・Gamma-Poisson 计数 (gamma_poisson_rate.jl) に対応。
using Test, Printf

superpose_rate(l1, l2) = l1 + l2
thin_rate(lam, p) = lam * p
# 条件付き Binomial(n,p) の平均・分散。
cond_mean(n, p) = n * p
cond_var(n, p) = n * p * (1 - p)

@testset "Poisson thinning and superposition: exact rates and moments" begin
    # 合成: λ1=2, λ2=3 -> 5。
    l1, l2 = 2, 3
    @test superpose_rate(l1, l2) == 5

    # 分割: λ=4, p=1/2 -> λA=λB=2, 和は λ に保存。
    lam, p = 4, 1//2
    la = thin_rate(lam, p)
    lb = thin_rate(lam, 1-p)
    @test la == 2
    @test lb == 2
    @test la + lb == lam

    # 条件付き: 総数 n=4, p=1/2 で E[N_A|N=4]=2, Var=4*1/2*1/2=1。
    n = 4
    @test cond_mean(n, p) == 2
    @test cond_var(n, p) == 1

    # 全分散分解 (N~Poisson(λ), E[N]=Var N=λ):
    # E[Var(N_A|N)] = λ p(1-p); Var(E[N_A|N]) = p^2 Var(N)=λ p^2; 和 = λp = Poisson(λp) 分散。
    E_cond_var = lam * p * (1-p)
    Var_cond_mean = p^2 * lam
    @test E_cond_var == 1       # 4 * 1/4
    @test Var_cond_mean == 1    # 4 * 1/4
    @test E_cond_var + Var_cond_mean == la   # = λp = 2, Poisson の平均=分散 (equidispersion)

    # 保存則: 分割後の率の和 = 元の率; 合流後の率 = 各率の和。
    for (L, pp) in ((4, 1//2), (8, 1//4), (3, 2//3))
        a = thin_rate(L, pp); b = thin_rate(L, 1-pp)
        @test a + b == L
        @test superpose_rate(a, b) == L
    end

    # 非対称分割 p=1/4: λA=1, λB=3。
    @test thin_rate(8, 1//4) == 2
    @test thin_rate(8, 3//4) == 6

    @printf("Poisson split/merge: λ=%s p=%s -> λA=%s λB=%s (sum conserved); superpose %s+%s=%s; total var λp(1-p)+λp²=λp=%s matches Poisson\n",
            string(lam), string(p), string(la), string(lb),
            string(l1), string(l2), string(superpose_rate(l1,l2)), string(la))
end
