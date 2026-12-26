# julia --startup-file=no experiments/convex_order_comonotonic.jl
# Convex order / comonotonic・countermonotonic 依存構造の exact core。
# 金融・保険のバスケット/アジアンオプションの依存関係によらないモデル自由上下限
# (Dhaene et al. comonotonicity) と同じ構造で、CG の相関する寄与の「和・平均」の
# 分散・裾が依存構造でどう変わるかを固定周辺分布の下で定量化する。
# CRN (crn_paired_difference) は差 A-B の正相関で分散↓、antithetic は平均の負相関で分散↓。
# ここでは和 S=X1+X2 について、正の完全相関 (comonotonic) が convex order で最大、
# 負の完全相関 (countermonotonic, 2 変数) が最小になることを stop-loss 変換で検証する。
using Test, Printf

# 周辺分布 A: {0,2} 各 1/2 (mean 1), B: {0,4} 各 1/2 (mean 2)。
# 依存構造だけを変えた同時分布 (x1, x2, prob)。
comon_joint  = [(0, 0, 1//2), (2, 4, 1//2)]                 # 完全正相関 (quantile を同じ U で)
counter_joint = [(0, 4, 1//2), (2, 0, 1//2)]               # 完全負相関 (2 変数)
indep_joint  = [(0, 0, 1//4), (0, 4, 1//4), (2, 0, 1//4), (2, 4, 1//4)]

sum_mean(j) = sum(p * (x1 + x2) for (x1, x2, p) in j)
sum_var(j) = begin
    m = sum_mean(j)
    e2 = sum(p * (x1 + x2)^2 for (x1, x2, p) in j)
    return e2 - m^2
end
# stop-loss / call 変換 E[(S-d)+]: convex order は全 d でこれの大小で特徴づけられる (等平均時)。
stoploss(j, d) = sum(p * max(x1 + x2 - d, 0) for (x1, x2, p) in j)

@testset "Convex order: counter <= independent <= comonotonic sum" begin
    # 周辺固定なので平均は依存構造によらず 3。
    @test sum_mean(comon_joint) == 3
    @test sum_mean(counter_joint) == 3
    @test sum_mean(indep_joint) == 3

    # 分散: counter 1 <= indep 5 <= comon 9 (x^2 は凸なので convex order は分散順を含む)。
    @test sum_var(counter_joint) == 1
    @test sum_var(indep_joint) == 5
    @test sum_var(comon_joint) == 9
    @test sum_var(counter_joint) < sum_var(indep_joint) < sum_var(comon_joint)

    # stop-loss 変換が全 d で順序: counter <= indep <= comon (= convex order)。
    for d in 0:6
        sl_c = stoploss(counter_joint, d)
        sl_i = stoploss(indep_joint, d)
        sl_m = stoploss(comon_joint, d)
        @test sl_c <= sl_i + 1e-12
        @test sl_i <= sl_m + 1e-12
    end

    # 代表点の exact 値 (Rational)。
    # d=2: counter 1, indep 3/2, comon 2。
    @test stoploss(counter_joint, 2) == 1
    @test stoploss(indep_joint, 2) == 3//2
    @test stoploss(comon_joint, 2) == 2
    # d=3: 1/2, 1, 3/2。
    @test stoploss(counter_joint, 3) == 1//2
    @test stoploss(indep_joint, 3) == 1
    @test stoploss(comon_joint, 3) == 3//2
    # d=4: 0, 1/2, 1。
    @test stoploss(counter_joint, 4) == 0
    @test stoploss(indep_joint, 4) == 1//2
    @test stoploss(comon_joint, 4) == 1
    # 端点 d=0 は E[S]=3 で全て等しく、d>=6 で全て 0。
    @test stoploss(comon_joint, 0) == stoploss(indep_joint, 0) == stoploss(counter_joint, 0) == 3
    @test stoploss(comon_joint, 6) == stoploss(indep_joint, 6) == stoploss(counter_joint, 6) == 0

    # 解釈: 正の完全相関は和の凸関数期待値 (分散・call/stop-loss) を最大化し、
    # 負の完全相関 (2 変数) は最小化する。独立はその中間。
    @test stoploss(comon_joint, 2) > stoploss(indep_joint, 2) > stoploss(counter_joint, 2)

    @printf("Convex order: mean=3 all; Var counter=%s indep=%s comon=%s; stoploss(d=3) counter=%s indep=%s comon=%s (counter<=indep<=comon)\n",
            string(sum_var(counter_joint)), string(sum_var(indep_joint)), string(sum_var(comon_joint)),
            string(stoploss(counter_joint, 3)), string(stoploss(indep_joint, 3)), string(stoploss(comon_joint, 3)))
end
