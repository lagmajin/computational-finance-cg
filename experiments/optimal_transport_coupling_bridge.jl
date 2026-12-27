# julia --startup-file=no experiments/optimal_transport_coupling_bridge.jl
# FE->CG 橋渡し (最適輸送/Wasserstein・robust finance 編): 共通乱数 CRN と対偶変量の extremal
# カップリングを、Kantorovich/rearrangement の最適輸送定理として exact 全列挙で統一する core。
#
# 2 つの周辺分布 X,Y の「カップリング」(同時分布) は無数にある。1 次元では:
#   - comonotonic カップリング (同じ U の分位, X=Qx(U), Y=Qy(U); 順列では同順位 identity) が
#     凸な距離コスト (x-y)^2, |x-y| の期待輸送コストを最小にする (Wasserstein 最適輸送・
#     rearrangement)。同一周辺なら X=Y でコスト 0 = W1=W2=0。
#   - countermonotonic カップリング (Qx(U), Qy(1-U); 逆順位 reverse) は負の依存の extremum で、
#     同一一様離散では E[(X-Y)^2] と E|X-Y| (Spearman footrule 最大) を最大にする。
# 独立/積カップリングはその中間。Fréchet-Hoeffding 境界 (frechet_copula_bounds) の M=min(u,v)
# (comonotonic), W=max(u+v-1,0) (countermonotonic) はコピュラの点wise 上下界だが、ここでは
# Birkhoff-von Neumann (二重確率行列は置換行列の凸結合) のもと全 n! 置換を列挙し、輸送コストの
# 大域的な最小/最大が同順位/逆順位にあることを直接検証する (Wasserstein 距離と rearrangement)。
#
# CRN/対偶/QMC の統一 (CG 側の経路・画素・レベルの乱数カップリング):
#   - 差 D=A-B の分散 Var(A-B)=2v(1-ρ)。comonotonic/CRN (同じ乱数, ρ=+1) は A と B を最も近く
#     カップリングして差を最小化する (= 輸送コスト最小)。crn_paired_difference, paired_history_*,
#     camera_pair_roulette, control_variate_linear の制御/履歴・再投影ペアがこの族。
#   - 平均 (A+B)/2 の分散 v/2(1+ρ)。countermonotonic/antithetic (U と 1-U, ρ=-1) は平均分散を
#     最小化する負の extremum。antithetic_variates_pairing, rr_antithetic_pair_bridge,
#     qmc_discrepancy_koksma/sobol がこの族。
#   つまり最適輸送は「差の CRN は同順位、平均の対偶は逆順位」という対偶/共通乱数の使い分けに
#   大域最適性の理論的根拠を与える。
#
# FE 側の高度な輸入: Fréchet-Hoeffding/comonotonicity は保険・信用ポートフォリオ CDO や
#   counterparty/ CVA・robust なデリバティブ価格付けで「依存構造が不明なときの最悪/最良バスケット
#   価格境界」を与え (frechet_copula_bounds の信用リスク対応)、Wasserstein 距離は分布間の
#   robust 不確実性セット (Wasserstein DRO; dro_chi_square_ambiguity の別の ambiguity 族) や
#   リスク計測・資本配分に使われる。RN/IS の測度変換 (zero_variance_is, rn_derivative_is) も
#   提案分布と目標分布のカップリング/輸送とみなせる。
#
# 注意: 同一・1 次元・単調な離散周辺の exact 列挙 toy (n=3,4)。一般の周辺では W1 最適写像は
#   単調分位写像だが、高次元・非単調ペイオフ (コースティクス・可視性・複数散乱) では rank カップ
#   リングがそのまま最適とは限らず、実トレーサの対偶/CRN は大サンプルで ρ≈0 に中立化するという
#   本プロジェクトの実測 (docs/findings.md Issue #1, 対偶ゲート) とも整合。実レンダラ/MIMC 検証は
#   クラウド Linux/Julia ランナーと実測が要る。Julia 1.13.5 フルパス --startup-file=no, stdlib のみ。
using Test, Printf

# n! 個の順列 (0..n-1 の bijection) を再帰生成 (Combinatorics 不要)。
function allperms(n)
    perms = Vector{Vector{Int}}()
    function gen(avail::Vector{Int}, cur::Vector{Int})
        if isempty(avail)
            push!(perms, copy(cur))
        else
            for idx in eachindex(avail)
                v = avail[idx]
                push!(cur, v)
                gen(vcat(avail[1:idx-1], avail[idx+1:end]), cur)
                pop!(cur)
            end
        end
    end
    gen(collect(0:n-1), Int[])
    return perms
end

@testset "FE->CG bridge: OT extremal couplings — comonotonic CRN min cost, countermonotonic max" begin
    for n in (3, 4)
        perms = allperms(n)
        @test length(perms) == factorial(n)

        # 各順列 π: x=k-1 を y=π[k] と対にする決定論カップリング (一様周辺, 各ペア確率 1/n)。
        msc = Vector{Rational{Int}}(undef, length(perms))  # E[(X-Y)^2]
        mac = similar(msc)                                  # E|X-Y|
        exy = similar(msc)                                  # E[XY]
        for (j, π) in enumerate(perms)
            s2 = 0//1; sa = 0//1; sp = 0//1
            for k in 1:n
                x = k-1; y = π[k]
                d = x - y
                s2 += d*d
                sa += abs(d)
                sp += x*y
            end
            msc[j] = s2/n
            mac[j] = sa/n
            exy[j] = sp/n
        end

        id  = collect(0:n-1)      # comonotonic / 同順位 (CRN: U と U)
        rev = collect(n-1:-1:0)   # countermonotonic / 逆順位 (antithetic: U と 1-U)
        j_id  = findfirst(p -> p == id, perms)
        j_rev = findfirst(p -> p == rev, perms)

        min_msc, max_msc = extrema(msc)
        min_mac, max_mac = extrema(mac)
        min_exy, max_exy = extrema(exy)

        E2 = (n-1)*(2n-1)//6      # E[X^2], 一様 0..n-1
        EX = (n-1)//2            # E[X]

        # comonotonic (同一周辺・同順位) は X=Y でコスト 0 = 全カップリングの最小 (Wasserstein)。
        @test msc[j_id] == 0
        @test mac[j_id] == 0
        @test msc[j_id] == min_msc
        @test mac[j_id] == min_mac
        @test exy[j_id] == E2 == max_exy          # rearrangement: 同順が E[XY] 最大

        # countermonotonic は逆順で E[XY] 最小, 距離コスト最大 (rearrangement / footrule 最大)。
        @test exy[j_rev] == (n-1)*(n-2)//6 == min_exy
        @test msc[j_rev] == max_msc              # 二乗距離の最大は逆順
        @test mac[j_rev] == max_mac              # 絶対距離の最大も逆順が達成 (footrule floor(n²/2)/n)

        # 独立/積カップリング (bistochastic 行列, Birkhoff-von Neumann で順列の凸結合):
        # E[(X-Y)^2]=2 Var X, E|X-Y|=(n²-1)/(3n), E[XY]=EX²。すべて中間。
        msc_indep = (n*n-1)//6                   # 2 Var(X), Var 一様 0..n-1 = (n²-1)/12
        mac_indep = (n*n-1)//(3n)
        exy_indep = EX^2
        @test msc[j_id] <= msc_indep <= msc[j_rev]
        @test mac[j_id] <= mac_indep <= mac[j_rev]
        @test exy[j_rev] <= exy_indep <= exy[j_id]
        @test msc_indep == 2*(E2 - EX^2)

        # 二乗コストは E[X²]+E[Y²]-2E[XY] = 2E2-2E[XY] で全順列について exy と整合。
        for j in eachindex(perms)
            @test msc[j] == 2*E2 - 2*exy[j]
        end

        @printf("n=%d: W2^2 0 <= independent %s <= counter %s; W1 0 <= %s <= %s; E[XY] %s <= %s <= %s (comonotonic=CRN min transport, countermonotonic=antithetic max)\n",
                n, string(msc_indep), string(msc[j_rev]), string(mac_indep), string(mac[j_rev]),
                string(exy[j_rev]), string(exy_indep), string(exy[j_id]))
    end
end
