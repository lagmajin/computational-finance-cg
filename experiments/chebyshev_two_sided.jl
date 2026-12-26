# julia --startup-file=no experiments/chebyshev_two_sided.jl
# Chebyshev の両側不等式 exact core。
# 平均 μ・分散 σ² の任意の確率変数で P(|X-μ|>=a) <= σ²/a² (a>0)。
# 標準形 a=kσ で P(|X-μ|>=kσ) <= 1/k²。
# Cantelli の一片側 (cantelli_one_sided_bound, σ²/(σ²+a²)) の両側・古典版。
# 鋭さ (sharpness): X=±1 を各 1/(2k²), 0 を 1-1/k² とすると平均0・分散 1/k²・
# |X|>=1 の確率 1/k² で不等式が等式になる (Chebyshev の限界分布)。
using Test, Printf

@testset "Chebyshev two-sided: bound and sharp finite example" begin
    # 鋭い分布 k=2,3: 両端 ±1, 中央 0。
    for k in (2, 3)
        p_side = 1//(2*k*k)
        p_zero = 1 - 1//(k*k)
        @test 2*p_side + p_zero == 1

        mean = 1*p_side + (-1)*p_side + 0*p_zero
        @test mean == 0
        var = 1^2*p_side + (-1)^2*p_side - mean^2   # E[X^2]-μ²
        @test var == 1//(k*k)

        a = 1
        tail = 2*p_side                              # P(|X|>=1)
        @test tail == 1//(k*k)
        @test tail <= var/(a*a)                      # Chebyshev
        @test tail == var/(a*a)                      # 鋭い例では等式
    end

    # Rademacher X=±1 (各 1/2): 分散1, a=1 で tail=1=bound (等式)。
    @test 1//2 + 1//2 == 1
    rad_var = 1
    @test 1 <= rad_var/(1*1)

    # 緩い例: Rademacher で a=2 なら |X|>=2 は不可能 tail=0 < 1/4。
    @test 0 <= rad_var/(2*2)
    @test 0 < rad_var/(2*2)

    @printf("Chebyshev two-sided: P(|X-mu|>=a) <= var/a^2; sharp family +/-1 prob 1/(2k^2) gives tail=1/k^2=bound for k=2,3; Cantelli is the one-sided improvement\n")
end
