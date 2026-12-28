# julia --startup-file=no experiments/brier_scoring_rule_bridge.jl
# 予測評価/確率較正: Brier スコアと Murphy 分解 (信頼性-解像度-不確実性), proper scoring rule。
# パイロット/holdout/crossfit・実トレーサ RR/IS/ヒット確率の「正直な採点」を MC の外に exact で持つ。
#
# 二値予報 p_k・観測 o∈{0,1}, Brier BS=(1/N)Σ(p_i-o_i)^2 (小さいほど良い)。予報を確率 bin で
# グループ化し bin k の予報 p_k・件数 n_k・ヒット h_k・観測頻度 obar_k=h_k/n_k・重み w_k=n_k/N,
# 全ヒット率 obar=Σw obar_k とすると Murphy 分解:
#   BS = REL - RES + UNC
#   REL = Σ w_k (p_k-obar_k)^2                 (信頼性/較正誤差; 完全較正 p_k=obar_k で 0)
#   RES = Σ w_k (obar_k-obar)^2                (解像度; bin 頻度が climatology から分かれるほど大)
#   UNC = obar(1-obar)                         (不確実性; 事象の基礎頻度による下限)
# 各 bin の平均 Brier = p_k^2-2p_k obar_k+obar_k = (p_k-obar_k)^2 + obar_k(1-obar_k)。
#
# Proper scoring rule: 真の事象確率 π, 予報 q のとき期待 Brier
#   E_o[(q-o)^2] = q^2(1-π)+(1-q)^2 π = (q-π)^2 + π(1-π)
# は q=π で最小 (π(1-π)); 正直に真の確率を予報する誘因。log score も strictly proper だが log/Float。
#
# FE↔CG/MC 対応: 実トレーサ/パイロットが出す RR 生存 q・ゼロヒット/ヒット率・CMC/条件付き脱出推定・
# HMM/GlassScene 事後確率・Beta-Binomial/Gamma-Poisson の信用/ヒット率を、複数 seed/holdout で
# 採点・較正する外側の規範。rr_efficiency_multiseed/rr_optimal/conditional_rr の単発効率比が
# findings §3/§6 で seed 間 5 倍超・CI 不足とされる問題に対し、Brier/REL は「確率予測が較正されて
# いるか」を Var×Cost/ESS とは別軸で評価する。pixel_pilot_crossfit/history_bias_holdout_selection/
# selection_bias_fdr/same_sample_bias/evpi_evsi_pilot_value の holdout・crossfit・選択バイアス・
# 情報価値と接続。beta_binomial_credible/gamma_poisson_rate/hmm_switching_filter/
# bernoulli_fisher_pilot は事後/予報を作る側で、本 core はそれらを評価する scoring rule 側。
# 区別: selection_bias_fdr は多重検定/FDR、evpi/evsi は情報価値であり、確率スコアの較正分解ではない。
# 注意: 二値・グループ化・Rational の exact/toy。連続/多クラス・log score・重い裾の稀事象確率の
# 較正には独立サンプルとマルチ seed/CI (findings §3/§6, クラウド/実トレーサ) が要る。
using Test, Printf

# bins: (予報 p, 件数 n, ヒット h)。obar=h/n, w=n/N。
function murphy(bins)
    N = sum(n for (p, n, h) in bins)
    H = sum(h for (p, n, h) in bins)
    obar = H//N
    BS = 0//1; REL = 0//1; RES = 0//1
    for (p, n, h) in bins
        ok = h//n
        w = n//N
        BS  += w*(p*p - 2*p*ok + ok)
        REL += w*(p - ok)^2
        RES += w*(ok - obar)^2
    end
    UNC = obar*(1-obar)
    return (BS=BS, REL=REL, RES=RES, UNC=UNC, obar=obar)
end

expected_brier(π, q) = q^2*(1-π) + (1-q)^2*π

@testset "Brier/Murphy decomposition and proper scoring rule" begin
    # 3 bin, 各 n=4, N=12, h=1,3,2 -> obar_k=1/4,3/4,1/2, 全体 obar=1/2。
    m = murphy(((1//4,4,1), (1//2,4,3), (3//4,4,2)))
    @test m.obar == 1//2
    @test m.BS == 1//4                  # 直接 bin 平均の重み和 1/16+1/12+5/48
    @test m.REL == 1//24                # (1/3)[0 + 1/16 + 1/16]
    @test m.RES == 1//24                # obar 1/4,3/4,1/2 vs 1/2
    @test m.UNC == 1//4
    @test m.BS == m.REL - m.RES + m.UNC # Murphy 分解の恒等式
    @test m.REL > 0 && m.RES > 0        # B,C が過小/過大予報で較正誤差あり、bin は分離

    # 完全較正データ: p_k=obar_k (1/4,1/2,3/4), h=1,2,3。REL=0, 恒等式は BS=-RES+UNC。
    c = murphy(((1//4,4,1), (1//2,4,2), (3//4,4,3)))
    @test c.REL == 0
    @test c.obar == 1//2
    @test c.BS == c.REL - c.RES + c.UNC
    @test c.BS == c.UNC - c.RES
    @test c.BS >= 0

    # Proper scoring: 真の π=1/4, 予報 q。期待 Brier=(q-π)^2+π(1-π), q=π で最小 3/16。
    π = 1//4
    @test expected_brier(π, π) == π*(1-π) == 3//16
    for q in (0//1, 1//4, 1//2, 3//4, 1//1)
        @test expected_brier(π, q) == (q-π)^2 + π*(1-π)
    end
    @test expected_brier(π, π) <= expected_brier(π, 0//1)    # 1/4 <= 1/4 (q=0 も 1/4)
    @test expected_brier(π, π) <  expected_brier(π, 1//2)   # 3/16 < 1/4
    @test expected_brier(π, π) <  expected_brier(π, 1//1)   # 3/16 < 3/4
    @test expected_brier(π, 0//1) == 1//4
    @test expected_brier(π, 1//2) == 1//4
    @test expected_brier(π, 1//1) == 3//4

    @printf("Brier/Murphy: BS=%s = REL %s - RES %s + UNC %s (identity); calibrated REL=0; proper min E[BS](q=pi)=%s < q=1/2 %s, q=1 %s\n",
            string(m.BS), string(m.REL), string(m.RES), string(m.UNC),
            string(expected_brier(π,π)), string(expected_brier(π,1//2)), string(expected_brier(π,1//1)))
end
