# julia --startup-file=no experiments/rr_antithetic_pair_bridge.jl
# FE->CG 橋渡し (QMC/対偶・CRN 編): RR 生存抽選の antithetic ペアリング exact/MC コア。
#
# rr_control_variate_bridge.jl で、RR 経路 C=h+Zμ/q (決定論的未来 F=μ, Z~Bernoulli(q) の生存
# 抽選, 1/q は IS 尤度比補償) の「既知平均 μ に掛かる抽選ノイズ」を制御変数で hedge した。
# ここでは同じノイズを QMC/対偶変量 (antithetic variates) と CRN ペアリングで除去する対応コア。
#
# 2 本の RR 経路を対偶させる: 経路1は U~Uniform で生存 Z1=1{U<=q}, 経路2は antithetic な
# 1-U で生存 Z2=1{1-U<=q}=1{U>=1-q}。各 Z は周辺で Bernoulli(q) なのでペア平均
#   C_pair = (C1+C2)/2,  Ci = h + Zi μ/q
# は E[C_pair]=h+μ で不偏。U と 1-U は負相関なので Z1,Z2 も負の共分散を持ち、ペア平均の分散は
# 独立な 2 経路平均より小さい。q=1/2 では {U<=1/2} と {U>=1/2} が相補 (Z2=1-Z1, Z1+Z2=1) で
#   C_pair = h + μ/(2q)(Z1+Z2) = h+μ  (q=1/2)
# と全 U で定数 = ゼロ分散。これは制御変数 β*=μ/q (rr_control_variate_bridge) や zero-variance
# IS が達成するのと同じ「RR 抽選ノイズの完全除去」を、ペアリング (暗黙の制御変数) で実現する。
#
# 一般 q の exact 共分散: E[Z1Z2]=P(両者生存)=max(0,2q-1) ([0,q] と [1-q,1] の共通部分長) より
#   Cov(Z1,Z2) = max(0,2q-1) - q^2  =  q<=1/2 で -q^2,  q>=1/2 で -(1-q)^2。
# 相関 ρ=Cov/[q(1-q)] は q=1/2 で -1 (完全対偶), q→0,1 で 0。ペア分散 (決定論的未来):
#   Var(C_pair) = (μ/(2q))^2 [2q(1-q)+2Cov]  = q<=1/2: μ²(1-2q)/(2q), q>=1/2: μ²(2q-1)(1-q)/(2q²)。
# 独立 2 経路平均 Var_indep = μ²(1-q)/(2q) に対し比は q↔1-q 対称で q=1/4,3/4 とも 2/3, q=1/2 で 0。
# CRN の対偶平均則 avg_var_pair(v,ρ)=v/2(1+ρ) (crn_paired_difference: 平均は ρ=-1 で得, 差は
# ρ=+1 で得) がそのまま RR 抽選ペアに成立する。
#
# FE <-> CG 対応: antithetic/QMC (antithetic_variates_pairing, qmc_discrepancy_koksma,
#   sobol_bridge, temporal_antithetic), CRN/共通乱数 (crn_paired_difference,
#   camera_pair_roulette の CG 側対偶 gate, paired_history_*), 背後の IS/尤度比・annuity/
#   resolvent・Rao-Blackwell は rr_control_variate_bridge / light_path_rr_bridge /
#   zero_variance_is / rao_blackwell_total_variance と共通。
# 注意: 単一 RR 頂点・決定論的未来 (単一散乱子 N=2) の exact toy。未来がランダムなら物理残差
#   F-μ は対偶コインでは消えず (CV の残差 Var(F)/q と同じ), 高次元・複数散乱・実トレーサの
#   対偶/CRN 効果はクラウド Linux/Julia ランナーと実測が要る。q が albedo 並みに高いと U,1-U の
#   生存は重なり完全対偶にならない (ρ が 0 に近づく) 点も実務上の注意。
using Test, Printf, Random

rr_single_var(μ, q) = μ^2*(1-q)/q                 # 決定論的未来の素の RR 経路分散
anti_cov(q) = max(0//1, 2q-1) - q^2               # Cov(Z1,Z2), Z1=1{U<=q}, Z2=1{1-U<=q}
anti_corr(q) = anti_cov(q)/(q*(1-q))              # ρ (q=1/4,1/2,3/4 で定義)
indep_pair_var(μ, q) = rr_single_var(μ, q)/2      # 独立 2 経路平均の分散

# 対偶ペア平均の分散 (共分散ベースの統一式)。
function anti_pair_var(μ, q)
    var_sum = 2q*(1-q) + 2*anti_cov(q)            # Var(Z1+Z2)
    return (μ/(2q))^2 * var_sum
end

@testset "FE->CG bridge: antithetic RR coin pairing exact core" begin
    h, μ = 1//1, 1//2     # 単一散乱子 N=2, ρ=1/2, 生存後の決定論的未来 F=μ=hρ

    # --- q=1/2: U と 1-U で生存が相補 Z2=1-Z1, ペア平均は常に h+μ=3/2 (ゼロ分散) ---
    q = 1//2
    @test anti_cov(q) == -1//4
    @test anti_corr(q) == -1                       # 完全負相関
    @test anti_pair_var(μ, q) == 0
    # 2 領域 (U<1/2: 経路1生存 / U>1/2: 経路2生存) ともペア平均 3/2。
    @test (h + (h+μ/q))/2 == h+μ                   # 片方生存: (h + (h+μ/q))/2
    @test h+μ/q == 2                               # μ/q=(1/2)/(1/2)=1, 生存スコア h+1=2
    @test indep_pair_var(μ, q) == 1//8             # 独立 2 経路平均は var 1/4 の半分

    # --- q=1/4 (q<=1/2): 生存区間 [0,1/4] と [3/4,1] は非交差, 両者生存なし ---
    q = 1//4
    @test anti_cov(q) == -q^2 == -1//16
    @test anti_corr(q) == -q/(1-q) == -1//3
    # ペア平均: 両者終了 h=1 (確率 1-2q=1/2), 片方生存 h+μ/(2q)=2 (確率 2q=1/2)。
    p_term, p_one = 1-2q, 2q
    s_term, s_one = h, h+μ/(2q)
    @test (p_term, p_one) == (1//2, 1//2)
    @test (s_term, s_one) == (1, 2)
    mean_anti = p_term*s_term + p_one*s_one
    var_anti = p_term*(s_term-mean_anti)^2 + p_one*(s_one-mean_anti)^2
    @test mean_anti == 3//2
    @test var_anti == 1//4
    @test anti_pair_var(μ, q) == 1//4
    @test indep_pair_var(μ, q) == 3//8             # 単経路 var 3/4 の半分
    @test var_anti < indep_pair_var(μ, q)
    @test var_anti/indep_pair_var(μ, q) == 2//3

    # --- q=3/4 (q>=1/2): 生存区間が [1/4,3/4] で重なり両者生存あり, Cov=-(1-q)^2 ---
    q = 3//4
    @test anti_cov(q) == -(1-q)^2 == -1//16
    @test anti_corr(q) == -(1-q)/q == -1//3
    # ペア平均: 片方のみ生存 4/3 (合計確率 2(1-q)=1/2), 両者生存 5/3 (確率 2q-1=1/2)。
    p_one, p_both = 2(1-q), 2q-1
    s_one = (h + (h+μ/q))/2                        # = h+μ/(2q) = 4/3
    s_both = h+μ/q                                 # 両方生存: 平均も h+μ/q = 5/3
    @test (p_one, p_both) == (1//2, 1//2)
    @test s_one == 4//3
    @test s_both == 5//3
    mean_anti = p_one*s_one + p_both*s_both
    var_anti = p_one*(s_one-mean_anti)^2 + p_both*(s_both-mean_anti)^2
    @test mean_anti == 3//2
    @test var_anti == 1//36
    @test anti_pair_var(μ, q) == 1//36
    @test indep_pair_var(μ, q) == 1//24            # 単経路 var 1/12 の半分
    @test var_anti < indep_pair_var(μ, q)
    @test var_anti/indep_pair_var(μ, q) == 2//3

    # --- 対偶平均則 (CRN): v/2(1+ρ) が RR ペアでも成立, q↔1-q で比が対称 ---
    for q in (1//4, 1//2, 3//4)
        v = rr_single_var(μ, q)
        ρ = anti_corr(q)
        @test anti_pair_var(μ, q) == v/2*(1+ρ)     # crn avg_var_pair(v,ρ) と同じ
        @test anti_pair_var(μ, q) <= indep_pair_var(μ, q)
    end
    # q=1/4 と 3/4 の分散比は同じ 2/3, q=1/2 は 0 (完全対偶)。
    ratio(μ,q) = anti_pair_var(μ,q)/indep_pair_var(μ,q)
    @test ratio(μ,1//4) == ratio(μ,3//4) == 2//3
    @test ratio(μ,1//2) == 0

    @printf("RR antithetic bridge: q=1/2 pair constant h+mu=3/2 (zero var, rho=-1); q=1/4 and 3/4 anti pair var ratio 2/3 of independent (Cov=-1/16); CRN avg law v/2(1+rho) holds\n")
end

@testset "Seeded MC: antithetic RR pairing vs independent pairs" begin
    rng = MersenneTwister(20261227)
    Npairs = 200_000
    h = 1.0; μ = 0.5

    for (q, v_anti_exact, v_ind_exact) in ((0.5, 0.0, 1/8), (0.75, 1/36, 1/24))
        anti  = Vector{Float64}(undef, Npairs)
        indep = Vector{Float64}(undef, Npairs)
        for k in 1:Npairs
            # 対偶ペア: 1 つの U と 1-U で 2 経路の生存抽選。
            U = rand(rng)
            z1 = U <= q
            z2 = (1.0-U) <= q
            c1 = h + (z1 ? μ/q : 0.0)
            c2 = h + (z2 ? μ/q : 0.0)
            anti[k] = (c1+c2)/2
            # 独立ペア: 別々の U で 2 経路。
            u1, u2 = rand(rng), rand(rng)
            d1 = h + ((u1 <= q) ? μ/q : 0.0)
            d2 = h + ((u2 <= q) ? μ/q : 0.0)
            indep[k] = (d1+d2)/2
        end
        ma = sum(anti)/Npairs
        va = sum((x-ma)^2 for x in anti)/(Npairs-1)
        mi = sum(indep)/Npairs
        vi = sum((x-mi)^2 for x in indep)/(Npairs-1)

        @test abs(ma - 1.5) < 0.02
        @test abs(mi - 1.5) < 0.02
        @test va < vi
        if q == 0.5
            @test va < 1e-10                       # 対偶で完全相補 -> ペア平均は定数
            @test abs(vi - v_ind_exact) < 0.02
        else
            @test abs(va - v_anti_exact) < 0.015
            @test abs(vi - v_ind_exact) < 0.02
            @test isapprox(va/vi, 2/3; atol=0.1)
        end
        @printf("RR antithetic MC q=%.2f: anti mean=%.5f var=%.5f (exact %s); indep mean=%.5f var=%.5f (exact %s); anti<indep=%s\n",
                q, ma, va, string(v_anti_exact), mi, vi, string(v_ind_exact), va < vi)
    end
end
