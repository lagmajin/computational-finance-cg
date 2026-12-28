# julia --startup-file=no experiments/risk_pooling_square_root_bridge.jl
# OR/在庫・集約: 多拠点リスクプーリングの平方根法則 (square-root law / portfolio effect) と
# 相関によるプーリング効果の減衰を exact Rational で検証し、MC パイロット/レベル/状態別集約・
# レンダファーム/履歴バッファの集約と相関 (CRN/OT/ESS) に橋渡しする。
#
# n 拠点の各需要 D_i は平均 μ_d・共通リードタイム sd σ (i=1..n, 同一サービス係数 z)。
# 拠点別の安全在庫 SS_i=zσ、分散在庫 SS_dec=n zσ。独立需要なら集約需要 ΣD_i の分散 nσ²,
# sd σ√n で、1 拠点集約 SS_cent=zσ√n。比 SS_cent/SS_dec=√n/n=1/√n、削減率 1-1/√n。
# 完全平方 n=1,4,9,16 で √n を Rational の整数 root として exact 検算する (一般 n は Float)。
#
# 相関 ρ: Var(ΣD_i)=nσ²+n(n-1)ρσ²=nσ²[1+(n-1)ρ]。ρ=0 で √n のプーリング便益、ρ=1 (完全正相関,
# comonotonic) で sd=σ n・SS_cent=n zσ=SS_dec となり便益 0。金融の分散投資と同じ共分散/相関の
# 骨格で、frechet_comonotonic / optimal_transport_coupling / crn_paired_difference /
# antithetic / total_covariance / risk_parity / cov_shrink の「独立ノイズは集約で減り、共通
# ショック・正相関は分散効果を消す」原理と通じる。
#
# 区別: safety_stock_reorder.jl は単一拠点のリードタイム需要 σ_LT=σ√L と ROP、eoq_batch_size.jl は
# サイクル/段取りロット、newsvendor_critical_fractile.jl は単期 over/underage、本 core は多拠点・
# 多サンプルの集約 (ポートフォリオ効果 √n)。risk_parity/markowitz/cov_shrink/APT は金融資産の
# ウェイト/共分散で、ここは物理在庫・容量・サンプル/バッファ集約だが √n と相関の数学は共通。
using Test, Printf

per_location_ss(z, σ) = z*σ
decentralized_ss(n, z, σ) = n*per_location_ss(z, σ)
agg_sd_indep(root, σ) = σ*root                 # n=root², 独立: σ√n
agg_var_corr(n, σ, ρ) = n*σ^2*(1+(n-1)*ρ)     # Var(ΣD_i), 共通 σ・相関 ρ

@testset "Risk pooling square-root law: n-location consolidation and correlation" begin
    z = 2//1; σ = 3//1                        # サービス係数, 拠点あたりリードタイム sd (Rational で / を exact に)
    ss_i = per_location_ss(z, σ)
    @test ss_i == 6

    # 独立需要: 完全平方 n で √n を整数 root として exact。
    for (n, root) in ((1,1), (4,2), (9,3), (16,4))
        @test n == root^2
        ss_dec = decentralized_ss(n, z, σ)
        ss_cent = z*agg_sd_indep(root, σ)
        ratio = ss_cent/ss_dec
        reduction = 1 - ratio
        @test ss_dec == 6*n
        @test ss_cent == 6*root
        @test ratio == 1//root                # 1/√n
        @test reduction == 1 - 1//root        # 1-1/√n
    end

    # n=4 の代表値: 分散 24 -> 集約 12 (半減, 50% 削減)。
    n = 4
    @test decentralized_ss(n, z, σ) == 24
    @test z*agg_sd_indep(2, σ) == 12
    @test 12/24 == 1//2 && 1 - 12/24 == 1//2

    # 相関端点: ρ=0 は独立 (集約分散 nσ²=36, sd6, SS12, 半減)。ρ=1 は完全正相関
    # (comonotonic) で集約分散 n²σ²=144, sd12, SS24, プーリング便益 0。
    @test agg_var_corr(n, σ, 0) == 36
    @test agg_var_corr(n, σ, 1) == 144
    sd0, sd1 = σ*2, σ*n
    @test agg_var_corr(n, σ, 0) == sd0^2
    @test agg_var_corr(n, σ, 1) == sd1^2
    ss_c0, ss_c1 = z*sd0, z*sd1
    @test ss_c0 == 12 && ss_c1 == 24
    @test ss_c0/decentralized_ss(n,z,σ) == 1//2   # 独立: √n プーリング
    @test ss_c1/decentralized_ss(n,z,σ) == 1      # 完全正相関: 便益なし

    # 共分散展開の恒等式: Var(ΣD_i)=nσ²+n(n-1)ρσ² = Var+平均² のモーメント分解とも整合。
    @test agg_var_corr(n, σ, 0) == n*σ^2
    @test agg_var_corr(n, σ, 1) == n*σ^2 + n*(n-1)*σ^2

    @printf("Risk pooling: z=%s sigma=%s per-loc SS=%s; n=4 independent SS %s->%s (ratio 1/sqrt4=1/2, -50%%); rho=1 comonotonic SS=%s (no benefit); n=16 ratio 1/4 (-75%%)\n",
            string(z), string(σ), string(ss_i), string(decentralized_ss(4,z,σ)),
            string(ss_c0), string(ss_c1))
end
