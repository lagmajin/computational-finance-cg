# julia --startup-file=no experiments/solow_growth.jl
# Solow 成長モデルの定常状態 exact core (マクロ経済学・資本蓄積)。
# 労働者1人あたり y=k^α (Cobb-Douglas), 貯蓄率 s, 減耗 δ, 人口成長 n。
# 定常では実投資 s y が必須投資 (δ+n)k と釣り合う: s k^α=(δ+n)k。
# α=1/2 のとき √k*=s/(δ+n),  k*=(s/(δ+n))², y*=s/(δ+n), c*=(1-s)y*。
# Cobb-Douglas ミクロ需要 (cobb_douglas_demand.jl) のマクロ・ダイナミクス版。
using Test, Printf

solow_kstar(s, δ, n) = (s/(δ+n))^2
solow_ystar(s, δ, n) = s/(δ+n)          # α=1/2: y*=√k*=s/(δ+n)
solow_cstar(s, δ, n) = (1-s)*solow_ystar(s, δ, n)

@testset "Solow growth: steady-state capital, output, consumption" begin
    # s=1/5, δ=1/20, n=1/20 -> δ+n=1/10, s/(δ+n)=2。
    s, δ, n = 1//5, 1//20, 1//20
    @test δ+n == 1//10

    kstar = solow_kstar(s, δ, n)
    ystar = solow_ystar(s, δ, n)
    cstar = solow_cstar(s, δ, n)
    @test kstar == 4
    @test ystar == 2
    @test cstar == 8//5

    # 定常条件: s y* = (δ+n) k* (実投資 = 減耗+人口成長の必須投資)。
    @test s*ystar == (δ+n)*kstar
    @test s*ystar == 2//5

    # 貯蓄率 s の増加は k*, y* を増やす (c* は golden rule 付近で非単調、ここでは y,k のみ)。
    @test solow_kstar(2//5, δ, n) > kstar
    @test solow_ystar(2//5, δ, n) > ystar

    # 人口成長/減耗 δ+n の増加は k*, y* を下げる (希薄化・更新負担)。
    @test solow_kstar(s, 1//10, 1//10) < kstar

    # golden rule: Cobb-Douglas では s_gold=α=1/2 が c* を最大化。s=1/5<1/2 はそれ未満。
    # (c* が s で単調増でないことは note 参照; この toy では α=1/2, s=1/5 の値のみ固定。)

    @printf("Solow: s=%s delta=%s n=%s -> k*=%s y*=%s c*=%s; steady investment s y*=%s = (d+n)k*; s below golden-rule alpha=1/2\n",
            string(s), string(δ), string(n), string(kstar), string(ystar), string(cstar),
            string(s*ystar))
end
