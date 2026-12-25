# julia --startup-file=no experiments/selection_bias_fdr.jl
# 選択バイアス補正 (Deflated Sharpe / winner's curse) と多重検定 (FWER/Bonferroni/FDR-BH) の exact core。
# 金融では Bailey & Lopez de Prado の Deflated Sharpe Ratio / Backtest Overfitting 確率として、
# 「N 個の戦略・設定を訓練データで一番良く見えたものだけ採用する」と見せかけの性能が膨らむ問題を扱う。
# CG の適応パイロット・変種/窓/ペア写像/シード選択、MLMC の 41 レベル同時上限 (0.05/41) と同じ構造で、
# 単一シードの勝者が消える・in-sample 楽観 (same_sample_bias.jl, pilot_misallocation_cost.jl)、
# crossfit/holdout (pixel_pilot_crossfit.jl, history_holdout_selection.jl) の理論的背景を与える。
using Test, Printf

# 帰無仮説の下で N 個の独立 p 値が一様(0,1)のとき、少なくとも1つが α 以下になる FWER。
fwer_independent(alpha, N) = 1 - (1 - alpha)^N
# Bonferroni: 各検定を α/N にすれば和集合の上界 N*(α/N)=α で FWER を α 以下に抑える。
bonferroni_per_level(alpha, N) = alpha / N
bonferroni_union_bound(alpha, N) = N * bonferroni_per_level(alpha, N)
bonferroni_independent_fwer(alpha, N) = fwer_independent(bonferroni_per_level(alpha, N), N)

# Winner's curse (p 値空間): N 個の独立一様の最小値の期待値 = 1/(N+1)。
# 効果ゼロでも N 個試すと最良 p は 1/(N+1) 付近へ膨らみ、N=41 では ~0.024 で 0.05 を切る。
expected_min_uniform(N) = 1 // (N + 1)

# Benjamini-Hochberg step-up (FDR 制御): 昇順 p と目標 q。r* = max{r : p_(r) <= r q/m} を返す。
function bh_reject_count(pvals, q)
    p = sort(collect(pvals))
    m = length(p)
    rstar = 0
    for r in m:-1:1
        if p[r] <= r * q / m
            rstar = r
            break
        end
    end
    return rstar
end

# Bonferroni (FWER): 全検定を同じ q/m と比較。
function bonferroni_reject_count(pvals, alpha_total)
    m = length(pvals)
    return count(p <= alpha_total / m for p in pvals)
end

@testset "Deflated selection: FWER inflation, Bonferroni, BH/FDR, winner's curse" begin
    # 1) 全局帰無での FWER 膨張 1-(1-α)^N (厳密 Rational)。
    @test fwer_independent(1//2, 2) == 3//4
    @test fwer_independent(1//20, 1) == 1//20
    @test fwer_independent(1//20, 2) == 39//400          # 0.0975 > 0.05: 2 回見るだけで膨張

    # winner's curse の順序統計量。
    @test expected_min_uniform(1) == 1//2
    @test expected_min_uniform(2) == 1//3
    @test expected_min_uniform(6) == 1//7
    @test expected_min_uniform(41) == 1//42
    @test expected_min_uniform(41) < 1//20               # 41 回の null 試行で期待最良 p が 0.05 未満

    # 2) Bonferroni: 和集合上界 = α、独立な実 FWER は α 未満 (保守的)。
    α, N = 1//20, 2
    @test bonferroni_per_level(α, N) == 1//40
    @test bonferroni_union_bound(α, N) == α
    @test bonferroni_independent_fwer(α, N) == 79//1600  # 1-(39/40)^2
    @test bonferroni_independent_fwer(α, N) < α         # 79/1600 < 80/1600
    @test α / 4 == 1//80                                 # m=4 の Bonferroni/BH rank1 閾値
    @test 3α / 4 == 3//80                                # BH rank3 閾値

    # 3) BH step-up vs Bonferroni (m=4, q=1/20)。
    q = 1//20
    p = (1//1000, 1//50, 3//100, 1//10)   # 0.001, 0.02, 0.03, 0.10 (昇順)
    # BH 閾値 r q/m: 1/80, 1/40, 3/80, 1/20。r=1,2,3 合格、r=4 は 0.10>0.05 で不合格 -> r*=3。
    @test bh_reject_count(p, q) == 3
    @test bonferroni_reject_count(p, q) == 1             # p1=0.001 のみ q/m=1/80 以下
    # 全て大きい p (帰無寄り): BH/Bonferroni ともに 0。
    p0 = (1//2, 1//2, 1//2, 1//2)
    @test bh_reject_count(p0, q) == 0
    @test bonferroni_reject_count(p0, q) == 0

    # 4) 連続スコアの winner's curse 規模 (Float 参考値、厳密 Rational ではない)。
    #    最大 z の期待値の漸近上界/主項 ~ sqrt(2 log N) (Deflated Sharpe の E[max] 近似と同じ規模)。
    for (Nf, ref) in ((6, 1.89), (41, 2.72))
        zscale = sqrt(2 * log(Nf))
        @test isapprox(zscale, ref; atol=0.02)
    end
    # N=41 の独立 null 試行で FWER ~ 1-(0.95)^41 ~ 0.878 (41 MLMC レベル/多数の変種・シード)。
    fwer41 = 1 - (0.95)^41
    @test isapprox(fwer41, 0.878; atol=0.01)

    @printf("Selection deflation: null FWER alpha=0.05 N=2 -> %s (inflation from 0.05); E[min p] N=6 -> %s, N=41 -> %s; Bonferroni independent FWER N=2 -> %s < union %s; BH rejects %d vs Bonferroni %d (m=4 q=0.05); Gaussian winner's-curse scale sqrt(2logN): N=6 %.2f, N=41 %.2f; global-null FWER N=41 ~ %.3f\n",
        string(fwer_independent(1//20, 2)), string(expected_min_uniform(6)), string(expected_min_uniform(41)),
        string(bonferroni_independent_fwer(1//20, 2)), string(1//20),
        bh_reject_count(p, q), bonferroni_reject_count(p, q),
        sqrt(2 * log(6)), sqrt(2 * log(41)), fwer41)
end
