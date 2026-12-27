# julia --startup-file=no experiments/hawkes_contagion_cluster_bridge.jl
# FE->CG 橋渡し (高頻度金融/伝播・点過程編): 自己励起 Hawkes 過程の分岐比・クラスタ過分散を
# exact Rational で検証し、firefly/caustic/パイロット稀事象ヒットのバースト的クラスタリングに接続。
#
# Hawkes 過程は「現在の強度が過去の事象で励起される」伝播/自己励起点過程。高頻度金融のオーダーフロー
# クラスタ・金融伝染 (contagion)・地震/事故の連鎖に使われる。線形指数核:
#   λ(t) = μ + Σ_{ti<t} α e^{-β(t-ti)},  μ=ベースライン, α=励起ジャンプ, β=減衰 (α,β,μ>0)。
# 核の積分 ∫_0^∞ α e^{-βs} ds = α/β = η は 1 事象あたりの期待子孫数 (= 分岐比 branching ratio)。
# η<1 (α<β) が亜臨界で定常版を持ち、定常平均強度は λ̄ = μ/(1-η)。η=1 臨界, η>1 超臨界では
# 有限の定常平均を持たない (爆発的/非定常)。
#
# クラスタ表現 (Hawkes-Oakes): 線形 Hawkes はポアソン μ の移民 (immigrant) と、各事象が平均 η の
# ポアソン子孫を持つ Galton-Watson クラスタの和と等しい。世代 g の期待事象率は μ η^g (移民 g=0,
# その子 μ η, ...) で、幾何和 Σ μ η^g = μ/(1-η)。1 移民クラスタの総子孫 C (Borel/ポアソン子孫
# GW) のモーメント E[C]=1/(1-η), Var(C)=η/(1-η)^3, E[C²]=1/(1-η)^3。長時間窓の計数は移民ポアソン
# × iid クラスタ C の複合ポアソンで、分散/平均比 (過分散指数) は
#   D = Var N / E N → E[C²]/E[C] = 1/(1-η)^2  (η=0 で 1 のポアソン等分散, η>0 で D>1 のクラスタ)。
#
# 注意: 分岐比 η<1 の亜臨界平均・臨界閾値は Galton-Watson の平均子孫 m (branching_extinction_
# galton_watson) や SIR の R0 (epidemic_sir_r0) と数学的に同じ臨界性を共有するが、ここの新規性は
# 「内生的な強度フィードバック + 点過程のクラスタ/過分散 + 伝染」であり、絶滅確率 q の固定点
# (branching_extinction) や区画感染動態 (SIR) の再導出ではない。
#
# FE <-> CG 対応: ホモジニアス Poisson の稀事象 (poisson_thinning_superposition, exponential_race,
#   gamma_poisson_rate, caustic_rare_event, tail_risk_floor) に対し、Hawkes は caustic/firefly・
#   MLMC パイロットのゼロヒット/スパイクが独立でなく連鎖・クラスタする状況の伝播モデル。自己励起強度
#   = 相関した稀ヒットのカスケード、分岐比 η = 連鎖/伝染の強さ、過分散 D=1/(1-η)^2 は窓あたり
#   ヒット数とパイロット分散のバースト・有効試行数 n·p のブレ・必要窓 T*=c/p (findings.md §3 の
#   疎で有界なスパイクモデル) の点過程側の説明。GARCH (garch_volatility) がボラ時系列のクラスタなら
#   Hawkes は事象到着のクラスタ。RR/経路分割 (rr_*, camera_pair_roulette) は高寄与経路を人為的に
#   分岐・間引くが 1/q 補償で平均不偏 (rr_martingale_invariance) であり、Hawkes の物理/統計的な
#   伝播クラスタとは別概念 (RR は分散中立なサンプラ操作、Hawkes はデータ生成過程の候補モデル)。
# 注意/次: 線形・ポアソン子孫 Hawkes の第1モーメント/クラスタ漸近の exact 検算で、連続指数核の
#   タイミング/Float シミュレーション・非線形/抑制核・μ,α,β の MLE 推定・有限窓境界/周辺化は未実装。
#   実 caustic/firefly の重い裾は findings で Pareto 尾が破綻し「ほぼ 0+有界スパイク」とされており
#   Hawkes が実レンダラで検証済みの過程ではない (伝播/クラスタのレンズと仮説)。ヒット時刻の実測・
#   クラウド Linux/Julia ランナー (JULIA_DEPOT_PATH=/workspace/.setup/depot, --project=. GlassScene/
#   BoxScene, Python 3.12) とログ解析が要る。Julia 1.13.5 フルパス --startup-file=no, stdlib のみ。
using Test, Printf

branching_ratio(α, β) = α/β
subcritical(η) = η < 1
stationary_rate(μ, η) = μ/(1-η)                 # η<1 のみ意味を持つ
gen_rate(μ, η, g) = μ*η^g
gen_partial(μ, η, G) = μ*(1-η^(G+1))/(1-η)      # g=0..G の幾何和 (η<1)
cluster_mean(η) = 1/(1-η)                       # E[C], Poisson 子孫 GW 総 progeny
cluster_second(η) = 1/(1-η)^3                    # E[C²] (Var C = η/(1-η)^3, Poisson σ²=η)
dispersion_index(η) = cluster_second(η)/cluster_mean(η)  # = 1/(1-η)^2

@testset "FE->CG bridge: Hawkes branching ratio, stationary intensity, cluster over-dispersion" begin
    # --- 分岐比 η=α/β (指数核の積分 = 1 事象あたり期待子孫) ---
    @test branching_ratio(1//2, 1//1) == 1//2
    @test branching_ratio(3//2, 2//1) == 3//4     # 非単位 β: (3/2)/2 = 3/4
    @test branching_ratio(0//1, 1//1) == 0        # 励起なし = ホモジニアス Poisson
    @test subcritical(1//2) && subcritical(3//4) && subcritical(0)
    @test !subcritical(1//1) && !subcritical(3//2)  # 臨界/超臨界: 定常版なし

    # --- 世代別率 μ η^g と幾何和: 移民 μ, 子 μ η, 孫 μ η² ... ---
    μ, η = 1//1, 1//2
    @test [gen_rate(μ, η, g) for g in 0:3] == [1, 1//2, 1//4, 1//8]
    @test gen_partial(μ, η, 3) == 15//8           # 1+1/2+1/4+1/8
    @test stationary_rate(μ, η) == 2              # 無限和 μ/(1-η)=2
    # η=3/4 の部分和/定常率。
    @test gen_partial(1//1, 3//4, 2) == 37//16    # 1+3/4+9/16
    @test stationary_rate(1//1, 3//4) == 4
    # η=0 は Poisson: 定常率 = ベースライン μ。
    @test stationary_rate(1//1, 0) == 1
    @test stationary_rate(2//1, 1//2) == 4        # μ スケール

    # 臨界 η=1 では世代率が μ のまま減衰せず部分和 μ(G+1) と発散 (定常平均なし)。
    @test sum(gen_rate(1//1, 1//1, g) for g in 0:3) == 4   # 1+1+1+1, G で増大
    # 超臨界 η>1 は幾何級数が発散し定常版は存在しない (stationary_rate は η<1 でのみ有効)。

    # --- Hawkes-Oakes ポアソンクラスタ: 総子孫 C と過分散指数 D ---
    # η=0 (Poisson 移民のみ): C=1, 等分散 D=1。
    @test cluster_mean(0) == 1
    @test cluster_second(0) == 1
    @test dispersion_index(0) == 1
    # η=1/2: E C=2, E C²=8, D=4 = 1/(1/2)²。
    @test cluster_mean(1//2) == 2
    @test cluster_second(1//2) == 8
    @test dispersion_index(1//2) == 4
    @test dispersion_index(1//2) == 1/(1-1//2)^2
    # η=3/4: E C=4, E C²=64, D=16。
    @test cluster_mean(3//4) == 4
    @test cluster_second(3//4) == 64
    @test dispersion_index(3//4) == 16
    # 過分散は η (連鎖/伝染強度) に単調増加し η→1 で発散 (臨界クラスタ/長い連鎖)。
    @test dispersion_index(3//4) > dispersion_index(1//2) > dispersion_index(0)
    @test dispersion_index(1//2) > 1              # Poisson より分散大 (バースト/クラスタ)

    @printf("Hawkes bridge: eta=alpha/beta=1/2 stationary rate mu/(1-eta)=%s; cluster E[C]=%s E[C2]=%s dispersion D=1/(1-eta)^2=%s (Poisson eta=0 D=1); eta=3/4 D=%s -> critical clustering\n",
            string(stationary_rate(1,1//2)), string(cluster_mean(1//2)),
            string(cluster_second(1//2)), string(dispersion_index(1//2)),
            string(dispersion_index(3//4)))
end
