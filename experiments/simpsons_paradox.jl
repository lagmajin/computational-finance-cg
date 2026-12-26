# julia --startup-file=no experiments/simpsons_paradox.jl
# Simpson のパラドックス (交絡変数による集計と層別の逆転) の exact core。
# 各層では治療 T が対照 C より高い回復率でも、T が予後の悪い層に偏って配分されると
# 集計では T が C より低くなりうる。層内 vs 集計の方向逆転を Rational で検算する。
# 層化分散分解 (stratified_variance_decomposition.jl)・選択バイアス/FDR
# (selection_bias_fdr.jl, same_sample_bias.jl)・crossfit/holdout
# (pixel_pilot_crossfit.jl, history_holdout_selection.jl)・適応パイロット配分の
# 「交絡するレベル/履歴重症度での pooling の危険」に対する警告の古典例。
using Test, Printf

rate(rec, n) = rec // n

@testset "Simpson's paradox: within-stratum better, aggregate worse" begin
    # 2 層 (A=軽症/mild, B=重症/severe)。回復数/標本数。
    # A: T 10 例中 9 回復, C 90 例中 72 (8/10)。
    # B: T 90 例中 36 (4/10), C 10 例中 3 (3/10)。
    TA_n, TA_r = 10, 9
    CA_n, CA_r = 90, 72
    TB_n, TB_r = 90, 36
    CB_n, CB_r = 10, 3

    # 層 A 内: T 9/10 > C 72/90=4/5。
    @test rate(TA_r, TA_n) == 9//10
    @test rate(CA_r, CA_n) == 4//5
    @test rate(TA_r, TA_n) > rate(CA_r, CA_n)

    # 層 B 内: T 36/90=2/5 > C 3/10。
    @test rate(TB_r, TB_n) == 2//5
    @test rate(CB_r, CB_n) == 3//10
    @test rate(TB_r, TB_n) > rate(CB_r, CB_n)

    # 集計: T 45/100=9/20, C 75/100=3/4 で T < C (逆転)。
    T_tot_n, T_tot_r = TA_n + TB_n, TA_r + TB_r
    C_tot_n, C_tot_r = CA_n + CB_n, CA_r + CB_r
    @test (T_tot_n, T_tot_r) == (100, 45)
    @test (C_tot_n, C_tot_r) == (100, 75)
    @test rate(T_tot_r, T_tot_n) == 9//20
    @test rate(C_tot_r, C_tot_n) == 3//4
    @test rate(T_tot_r, T_tot_n) < rate(C_tot_r, C_tot_n)

    # 交絡の構造: T は重症 B に 90/100、C は軽症 A に 90/100 配分 (適応的割当の偏り)。
    @test TB_n // T_tot_n == 9//10       # T の 9 割が重症 B
    @test CA_n // C_tot_n == 9//10       # C の 9 割が軽症 A
    # 層サイズは各 100 で同じだが治療/対照の層内訳が逆。
    @test (TA_n + CA_n) == (TB_n + CB_n) == 100

    @printf("Simpson: within A T=%s>C=%s, within B T=%s>C=%s; but aggregate T=%s < C=%s (T 90%% severe B, C 90%% mild A)\n",
            string(rate(TA_r,TA_n)), string(rate(CA_r,CA_n)),
            string(rate(TB_r,TB_n)), string(rate(CB_r,CB_n)),
            string(rate(T_tot_r,T_tot_n)), string(rate(C_tot_r,C_tot_n)))
end
