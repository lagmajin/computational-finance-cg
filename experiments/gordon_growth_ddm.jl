# julia --startup-file=no experiments/gordon_growth_ddm.jl
# Gordon 成長モデル / 配当割引 (DDM) の exact core: 定率成長する永続配当の現在価値。
#   P = D1 / (r - g),  r>g,  D1=次期配当, r=資本コスト, g=永続成長率。
# コスト r は CAPM (capm_sml_alpha.jl) で決まりうる。duration/convexity
# (bond_duration_convexity.jl) と同じく r,g への PV 感度 (二次/Taylor) を持つ。
using Test, Printf

gordon_price(D1, r, g) = D1 / (r - g)
gordon_cost_of_equity(D1, P, g) = D1/P + g
# dP/dr = -D1/(r-g)^2, dP/dg = +D1/(r-g)^2 (P=D1(r-g)^-1)。
gordon_dP_dr(D1, r, g) = -D1 / (r-g)^2
gordon_dP_dg(D1, r, g) =  D1 / (r-g)^2

@testset "Gordon growth model: price, implied cost, PV sensitivity" begin
    # D1=4, r=1/10 (10%), g=1/20 (5%): r-g=1/20, P=80。
    D1, r, g = 4, 1//10, 1//20
    @test r > g
    @test r - g == 1//20
    P = gordon_price(D1, r, g)
    @test P == 80

    # インプライド資本コスト r = D1/P + g = 4/80 + 1/20 = 1/10。
    @test gordon_cost_of_equity(D1, P, g) == r

    # 感度: r-g=1/20, (r-g)^2=1/400, D1/(...)=1600。r 上昇で -1600、g 上昇で +1600。
    @test gordon_dP_dr(D1, r, g) == -1600
    @test gordon_dP_dg(D1, r, g) == 1600

    # 価格は r について減少、g について増加 (数値例でも確認)。
    P_r_up = gordon_price(D1, 3//20, g)   # r=15%
    P_g_up = gordon_price(D1, r, 3//40)   # g=7.5% (>5%)
    @test P_r_up < P
    @test P_g_up > P
    @test P_r_up == 40                    # r-g=3/20-1/20=2/20=1/10 -> 4/(1/10)=40
    @test P_g_up == 160                   # r-g=4/40-3/40=1/40 -> 4/(1/40)=160

    # g が r に近づくほど (r-g が小) 価格は大きく、感度も増す (duration 的)。
    P_near = gordon_price(D1, 1//10, 2//25)  # g=8%, r-g=2%=1/50
    @test P_near == 200
    @test P_near > P

    @printf("Gordon DDM: D1=%s r=%s g=%s P=%s; implied r=D1/P+g=%s; dP/dr=%s dP/dg=%s; r=15%% -> P=%s, g=7.5%% -> P=%s\n",
            string(D1), string(r), string(g), string(P),
            string(gordon_cost_of_equity(D1,P,g)),
            string(gordon_dP_dr(D1,r,g)), string(gordon_dP_dg(D1,r,g)),
            string(P_r_up), string(P_g_up))
end
