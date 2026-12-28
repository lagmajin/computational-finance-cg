# julia --startup-file=no experiments/fkg_harris_association_bridge.jl
# 確率不等式/相関: Harris/FKG 相関不等式 (製品測度の正の相関, association) exact core。
# 独立な座標 X_i (任意の Bernoulli 周辺 p_i) の製品測度で、座標非減少 f,g は
#   E[fg] >= E[f]E[g]  (Cov(f,g)>=0, 増加事象 A,B で P(A∩B)>=P(A)P(B))。
# 小さな Boolean キューブを全列挙して Rational で検証する。単一座標射影の独立座標では等号 0、
# 同じ増加関数 f=g では Cov=Var(f)>=0、増加 vs 減少 (countermonotonic/アンチテティック) では
# 負になり Harris の適用外であることも確認する。
#
# FE<->CG/MC 対応: 共通乱数 CRN (crn_paired_difference: 共有ショックは正相関 ρ で差分散
# Var(A-B)=2v(1-ρ) を下げる), OT の comonotonic/countermonotonic カップリング
# (optimal_transport_coupling, frechet_copula_bounds, convex_order_comonotonic,
# antithetic_variates_pairing), 共分散分解 (total_covariance_decomposition), 信頼性の
# コヒーレント系/k-out-of-n 冗長と共通原因故障 (birnbaum_importance, availability_reliability,
# risk_pooling_square_root の ρ=1 でプーリング便益 0), 実トレーサの共有シーン/caustic/履歴重なり
# (camera_pair_roulette, history_overlap, findings §5 の独立フレーム C≈0 vs 共有ショック) は
# 独立製品測度の association とその崩れ (共通原因・正相関) の対応関係にある。
# 区別: cauchy_schwarz/lp_holder はモーメント/ノルム不等式で製品測度の association ではない;
# frechet/OT/convex_order は結合の extremal 分布・変動性順序で、Harris は独立周辺の増加関数の
# 正相関定理; poisson_thinning/exponential_race は独立・XOR/superposition で BSC の Bernoulli
# 合成 (channel_data_processing) と近いが、本 core は増加関数の共分散符号が主題。
using Test

# {0,1}^n の全割当 x と製品確率 ∏ p_i^{x_i}(1-p_i)^{1-x_i}。
function cube_probs(p)
    n = length(p)
    out = Tuple{NTuple{n,Int}, Rational}[]
    for mask in 0:(2^n-1)
        x = ntuple(i -> (mask >> (i-1)) & 1, n)
        pr = 1//1
        for i in 1:n
            pr *= x[i] == 1 ? p[i] : (1-p[i])
        end
        push!(out, (x, pr))
    end
    return out
end

E(f, cube) = sum((pr*f(x) for (x, pr) in cube); init=0//1)
function cov_fg(f, g, cube)
    Ef = E(f, cube); Eg = E(g, cube)
    Efg = sum((pr*f(x)*g(x) for (x, pr) in cube); init=0//1)
    return Ef, Eg, Efg, Efg - Ef*Eg
end

OR2(x)  = min(1, x[1]+x[2])
AND2(x) = x[1]*x[2]
OR3(x)  = min(1, x[1]+x[2]+x[3])
AND3(x) = x[1]*x[2]*x[3]
MAJ3(x) = (x[1]+x[2]+x[3] >= 2) ? 1 : 0
OR12(x) = min(1, x[1]+x[2])
OR23(x) = min(1, x[2]+x[3])
PROJ1(x) = x[1]
PROJ3(x) = x[3]
NOR2(x) = (1-x[1])*(1-x[2])   # NOR = NOT OR = 1-OR (OR の減少補集合; De Morgan)

@testset "Harris/FKG association on product measures (exact cube enumeration)" begin
    # n=2 iid p=1/2, 確率和 1。
    c2 = cube_probs((1//2, 1//2))
    @test length(c2) == 4
    @test sum(pr for (_, pr) in c2) == 1

    # OR (増加) と AND (増加): AND⊆OR で fg=AND。Cov=p²(1-p)², p=1/2 で 1/16。
    Ef, Eg, Efg, Cov = cov_fg(OR2, AND2, c2)
    @test Ef == 3//4 && Eg == 1//4 && Efg == 1//4
    @test Cov == 1//16
    @test Cov >= 0
    # 一般 iid p: Cov=p²(1-p)² を p=1/3 でも exact 確認。
    c2b = cube_probs((1//3, 1//3))
    _, _, _, Cov_b = cov_fg(OR2, AND2, c2b)
    @test Cov_b == (1//3)^2*(2//3)^2 == 4//81

    # 増加 OR とその完全な減少補集合 NOR=1-OR (countermonotonic/アンチテティック):
    # Cov(OR,NOR)=Cov(OR,1-OR)=-Var(OR)=-(3/4)(1/4)=-3/16<0 (Harris は増加-減少に非適用)。
    _, _, _, Cov_neg = cov_fg(OR2, NOR2, c2)
    @test Cov_neg == -3//16
    @test Cov_neg < 0

    # n=3 非同一 p=(1/4,1/2,3/4) 製品測度でも Harris: 増加ペアは全て Cov>=0。
    p3 = (1//4, 1//2, 3//4)
    c3 = cube_probs(p3)
    @test length(c3) == 8
    @test sum(pr for (_, pr) in c3) == 1
    for (f, g) in ((OR3, AND3), (MAJ3, OR3), (OR12, OR23), (OR3, OR12))
        _, _, _, C = cov_fg(f, g, c3)
        @test C >= 0
    end

    # 独立座標の射影は Harris の等号: 製品測度で x1 と x3 は独立 -> Cov=0。
    _, _, _, C_ind = cov_fg(PROJ1, PROJ3, c3)
    @test C_ind == 0

    # comonotonic f=g では Cov=Var(f)=E[f](1-E[f])>=0 (OR3 で strict)。
    Ef3, _, _, C_self = cov_fg(OR3, OR3, c3)
    @test Ef3 > 0 && Ef3 < 1
    @test C_self == Ef3*(1-Ef3)
    @test C_self > 0

    println("Harris/FKG: n=2 OR/AND Cov=", string(1//16), " (=p^2(1-p)^2), OR vs decreasing NOR=1-OR Cov=",
            string(-3//16), "=-Var(OR); n=3 non-iid increasing pairs all Cov>=0; independent projections Cov=0 (equality)")
end
