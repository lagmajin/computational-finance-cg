# julia --startup-file=no experiments/gini_coefficient.jl
# Gini 係数 (所得/ばらつきの不平等指数) の exact core。
# iid 2 標本 X,X' に対し G = E|X-X'| / (2 μ),  μ=E[X]。
# 有限母集団では G = Σ_i Σ_j p_i p_j |x_i-x_j| / (2 μ)。
# ローレンツ曲線の面積に対応し、CS/Hölder/Paley/Cantelli の tail・分散 bound や
# ESS/Kish/HHI の重み集中度とは別の「ペア平均差によるばらつき指数」。
using Test, Printf

mean_x(vals, probs) = sum(probs[i]*vals[i] for i in eachindex(vals))
expected_abs_diff(vals, probs) =
    sum(probs[i]*probs[j]*abs(vals[i]-vals[j])
        for i in eachindex(vals), j in eachindex(vals))
gini(vals, probs) = expected_abs_diff(vals, probs) / (2*mean_x(vals, probs))

# 順序統計による別表現 (等確率 p=1/n): G = 2 Σ i x_(i)/(n Σx) - (n+1)/n。
function gini_rank_formula(sorted_vals)
    n = length(sorted_vals)
    sx = sum(sorted_vals)
    return 2*sum(i*sorted_vals[i] for i in 1:n) / (n*sx) - (n+1)//n
end

@testset "Gini coefficient: pairwise mean difference exact" begin
    # 2 点 {1,3} 各 1/2: μ=2, E|X-X'|=(0+2+2+0)/4=1, G=1/4。
    v = [1, 3]; p = [1//2, 1//2]
    @test mean_x(v, p) == 2
    @test expected_abs_diff(v, p) == 1
    @test gini(v, p) == 1//4
    @test gini_rank_formula(v) == 1//4

    # 完全平等: G=0。
    ve = [5, 5]; pe = [1//2, 1//2]
    @test expected_abs_diff(ve, pe) == 0
    @test gini(ve, pe) == 0

    # より不平等な {0,4}: μ=2, E|diff|=2, G=1/2。
    vu = [0, 4]; pu = [1//2, 1//2]
    @test expected_abs_diff(vu, pu) == 2
    @test gini(vu, pu) == 1//2
    @test gini(vu, pu) > gini(v, p) > gini(ve, pe)

    # 3 点でも確率和 1・G in [0,1]。
    v3 = [0, 2, 4]; p3 = [1//4, 1//2, 1//4]
    G3 = gini(v3, p3)
    @test sum(p3) == 1
    @test 0 <= G3 <= 1
    # μ=2; E|diff| を直接: 対称なので計算して G が Rational であること。
    @test mean_x(v3, p3) == 2
    @test G3 isa Rational

    @printf("Gini: {1,3} p=1/2 mu=%s E|X-X'|=%s G=%s (rank formula %s); equal=0, {0,4}=%s; pairwise mean-difference dispersion index\n",
            string(mean_x(v,p)), string(expected_abs_diff(v,p)), string(gini(v,p)),
            string(gini_rank_formula(v)), string(gini(vu,pu)))
end
