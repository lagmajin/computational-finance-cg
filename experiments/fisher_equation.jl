# julia --startup-file=no experiments/fisher_equation.jl
# Fisher 方程式 (名目金利・実質金利・期待インフレ) の exact core。
#   (1+i) = (1+r)(1+pi),  厳密離散;  i ≈ r+pi は対数/連続近似 (交差項 r pi を無視)。
# 単一資産 cost-of-carry (forward_cost_of_carry.jl)・FX CIP (covered_interest_parity.jl)・
# Gordon/WACC の割引率・Taylor ルール (taylor_rule.jl) の金利/インフレ対応の基礎。
using Test, Printf

fisher_nominal(r, pi) = (1+r)*(1+pi) - 1
fisher_exact_real_from_nominal(i, pi) = (1+i)/(1+pi) - 1

@testset "Fisher equation: exact cross term vs additive approximation" begin
    # r=3%, pi=2%。厳密名目 i=(1.03)(1.02)-1=5.06%。
    r, pi = 3//100, 2//100
    i_exact = fisher_nominal(r, pi)
    @test (1+r) == 103//100
    @test (1+pi) == 102//100
    @test i_exact == 253//5000          # 0.0506

    # 近似 r+pi=5% より厳密値は r pi=0.06% だけ高い (複利の交差項)。
    approx = r + pi
    cross = r*pi
    @test approx == 1//20               # 0.05
    @test cross == 3//5000              # 0.0006
    @test i_exact - approx == cross
    @test i_exact > approx

    # 逆算: 名目 i とインフレ pi から実質 r が復元できる。
    @test fisher_exact_real_from_nominal(i_exact, pi) == r

    # インフレゼロなら i=r (交差項なし)。
    @test fisher_nominal(r, 0) == r

    # 高インフレ・高金利ほど近似誤差 r pi は大きい (単調)。
    @test fisher_nominal(5//100, 10//100) - (5//100+10//100) > cross

    @printf("Fisher: r=%s pi=%s -> exact nominal i=%s (%.4f), approx r+pi=%s, cross r*pi=%s; exact > additive by compounding\n",
            string(r), string(pi), string(i_exact), Float64(i_exact),
            string(approx), string(cross))
end
