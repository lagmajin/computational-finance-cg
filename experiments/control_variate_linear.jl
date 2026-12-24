# julia --startup-file=no experiments/control_variate_linear.jl
# 線形コントロール variate の exact core (金融の分散低減 / MC 価格推定)。
# 既知平均 muC=E[C] の補助変数 C を使い Z = Y - beta*(C-muC)。
# 不偏 E[Z]=E[Y]。最適 beta*=Cov(Y,C)/Var(C) で分散 Var(Y)(1-rho^2)。
# hedge_ratio_basis_risk.jl と同じ最小二乗代数だが、推定量の分散低減として使う。
using Test, Printf

cv_est(y, c, muC, beta) = y - beta * (c - muC)
cv_mean(Y, C, muC, beta) = sum(cv_est(Y[k], C[k], muC, beta) for k in eachindex(Y)) // length(Y)
cv_var(Y, C, muC, beta) = begin
    Z = [cv_est(Y[k], C[k], muC, beta) for k in eachindex(Y)]
    m = sum(Z)//length(Z)
    sum((z - m)^2 for z in Z) // length(Z)
end
pop_mean(X) = sum(X)//length(X)
pop_var(X) = (m = pop_mean(X); sum((x-m)^2 for x in X)//length(X))
pop_cov(Y, C) = (my = pop_mean(Y); mc = pop_mean(C); sum((Y[k]-my)*(C[k]-mc) for k in eachindex(Y))//length(Y))

@testset "Linear control variate: unbiasedness and optimal beta" begin
    Y = (1, 2, 3, 4)
    C = (1, 1, 3, 3)
    muC = 2//1                      # 既知の補助平均
    muY = 5//2

    @test pop_mean(Y) == muY
    @test pop_mean(C) == muC
    @test pop_var(Y) == 5//4
    @test pop_var(C) == 1//1
    @test pop_cov(Y, C) == 1//1

    beta_star = pop_cov(Y, C) // pop_var(C)
    rho2 = pop_cov(Y, C)^2 // (pop_var(Y) * pop_var(C))
    @test beta_star == 1//1
    @test rho2 == 4//5

    # 不偏性: どの beta でも平均は muY。
    for beta in (0//1, 1//2, 1//1, 2//1, -1//1)
        @test cv_mean(Y, C, muC, beta) == muY
    end

    # 分散: beta*=1 で最小 Var(Y)(1-rho^2)=1/4。
    @test cv_var(Y, C, muC, 0//1) == 5//4      # 素の MC
    @test cv_var(Y, C, muC, 1//1) == 1//4      # 最適 CV
    @test cv_var(Y, C, muC, 2//1) == 5//4      # 過補正で元に戻る
    @test cv_var(Y, C, muC, -1//1) == 17//4    # 符号反転で悪化

    # 公式: Var(Y)-2*beta*Cov+beta^2*Var(C)。
    for beta in (-1//1, 0//1, 1//2, 1//1, 2//1)
        @test cv_var(Y, C, muC, beta) == pop_var(Y) - 2*beta*pop_cov(Y, C) + beta^2*pop_var(C)
    end
    @test pop_var(Y) * (1 - rho2) == 1//4

    @printf("CV: Var(Y)=%.2f -> Var(Y-beta*(C-muC))=%.2f at beta*=1 (rho^2=%.1f, 80%% reduction)\n",
            Float64(pop_var(Y)), Float64(cv_var(Y, C, muC, beta_star)), Float64(rho2))
end
