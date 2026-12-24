# julia --startup-file=no experiments/hedge_ratio_basis_risk.jl
# 金融の最小分散ヘッジ/クロスヘッジ比率と基底リスク (basis risk)。
# 被ヘッジ Y (Var a), ヘッジ手段 Z (Var b), 共分散 c。
# ヘッジ後 Y - h Z の分散を最小にする h*=c/b, 最小分散 a - c^2/b = a(1-rho^2)。
using Test, Printf

hedge_var(h, a, b, c) = a - 2h*c + h^2*b
optimal_h(b, c) = c/b
min_hedge_var(a, b, c) = a - c^2/b
rho_sq(a, b, c) = c^2/(a*b)

@testset "Minimum-variance hedge ratio and basis risk ceiling" begin
    # ノード MC の人口値: a=1, b=4, c=1 -> rho^2=1/4, h*=1/4, 残差 3/4。
    a, b, c = 1, 4, 1
    h = optimal_h(b, c)
    @test h == 1//4
    @test rho_sq(a, b, c) == 1//4
    @test min_hedge_var(a, b, c) == 3//4
    @test min_hedge_var(a, b, c) == a*(1 - rho_sq(a, b, c))
    # h* は分散の最小点: 近傍の h より小さい。
    @test hedge_var(h, a, b, c) < hedge_var(0, a, b, c)
    @test hedge_var(h, a, b, c) < hedge_var(1//2, a, b, c)
    @test hedge_var(h, a, b, c) == min_hedge_var(a, b, c)

    # 完全相関 rho^2=1 なら基底リスク 0 (完全ヘッジ)。
    a2, b2, c2 = 1, 1, 1
    @test rho_sq(a2, b2, c2) == 1
    @test min_hedge_var(a2, b2, c2) == 0
    # 相関 0 ならヘッジは無意味で残差は a のまま。
    @test min_hedge_var(1, 4, 0) == 1

    @printf("h*=%s, max removable rho^2=%s, irreducible basis risk=%s\n",
            string(h), string(rho_sq(a,b,c)), string(min_hedge_var(a,b,c)))
end
