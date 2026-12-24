# julia --startup-file=no experiments/rao_blackwell_total_variance.jl
# Rao-Blackwell/条件付き MC の分散削減を law of total variance で exact 検算。
# Var(X) = Var(E[X|Y]) + E[Var(X|Y)]。条件付き期待 E[X|Y] (RB 推定量) は
# 第2項 E[Var(X|Y)] だけ分散を除去する。
using Test, Printf

@testset "Law of total variance and Rao-Blackwell gain" begin
    # Y = +/-1, Z = +/-1/2 が独立・等確率。X = Y + Z, E[X]=0。
    outcomes = ((1, 1//2), (1, -1//2), (-1, 1//2), (-1, -1//2))
    pr = 1//4

    EX2 = sum(pr*(y+z)^2 for (y, z) in outcomes)
    @test EX2 == 5//4                       # Var(X) = Var Y + Var Z = 1 + 1/4

    # E[X|Y] = Y + E[Z] = Y (E[Z]=0)。その分散 Var(E[X|Y]) = Var Y = 1。
    cond_mean(y) = y                        # E[Z]=0
    Var_cond_mean = pr*(cond_mean(1))^2 + pr*(cond_mean(-1))^2
    @test Var_cond_mean == 1

    # 残り E[Var(X|Y)] = Var Z = 1/4。
    residual = EX2 - Var_cond_mean
    @test residual == 1//4
    @test EX2 == Var_cond_mean + residual   # 5/4 = 1 + 1/4

    # RB で除去される割合 = (1/4)/(5/4) = 1/5。
    removed_fraction = residual / EX2
    @test removed_fraction == 1//5
    @test Var_cond_mean < EX2

    # 条件付き MC (開口 NEE/CMC) は積分可能な方向を解析平均して同じ分解を行う。
    # 相関光源の共通ショック w を事後平均する RB (paired_history_rb.jl) も
    # この Var(E[error|data]) <= Var(error) の一般則の個別例。
    @printf("Var X=%s = RB var %s + removed %s; RB removes %s of variance\n",
            string(EX2), string(Var_cond_mean), string(residual), string(removed_fraction))
end
