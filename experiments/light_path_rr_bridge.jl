# julia --startup-file=no experiments/light_path_rr_bridge.jl
# 金融工学/MC の考え方を 3DCG 光輸送に橋渡しする exact core。
#
# レンダリング方程式 L = L_e + R L の Neumann/resolvent 解
#   L = (I-R)^{-1} L_e = Σ_{k>=0} R^k L_e
# は光の散乱経路の和 (= path tracing / 経路積分)。ここでは1散乱子・albedo ρ・
# 各頂点の測定 h・最大 N バウンスの有限経路を考え、ロシアンルーレット (RR) 打ち切りと
# 1/q の throughput 補償付き経路推定量の期待値を、RR の全分岐を期待値漸化式で exact 列挙し、
# RR なしの決定論経路和 h Σ ρ^t に一致 (生存確率 q に依存しない) ことを示す。
#
# FE <-> CG 対応辞書:
#   光散乱/albedo ρ・生存 q  = 割引・生存/継続確率 (年金・債券・Feynman-Kac/割引期待ペイオフ)
#   RR の 1/q 重み補償        = 尤度比/リスク中立確率・IS 重み (RN derivative, zero-variance IS)
#   RR 打ち切りと期待値保持   = optional stopping / Wald (停止しても平均は歪まない)
#   有限光経路和 h(1-ρ^N)/(1-ρ) = 有限年金 PV; 無限/resolvent h/(1-ρ) = 永久債/割引 resolvent
# 関連 exact: annuity_perpetuity, optional_stopping_wald, binomial_replication_rn,
#   zero_variance_is / rn_derivative_is, exponential_race; CG 実験: path_tracer_mlmc,
#   camera_pair_roulette, caustic_rare_event, pixel_pilot_crossfit, control_variate_linear,
#   antithetic_variates_pairing, qmc_discrepancy_koksma。
using Test, Printf

# 頂点 t・現在 throughput W からの RR 経路測定スコアの条件付き期待値 (到達条件付き)。
# 現在の測定 hW を加え、t<N-1 なら RR: 生存確率 q で次へ (throughput を ρ/q に補償)、
# 終了確率 1-q で未来なし。q と 1/q が打ち消して q によらない期待値になる。
function rr_expected_score(N, q, rho, h)
    function E(t, W)
        meas = h*W
        if t == N-1
            return meas                              # 最大バウンスで強制終了 (RR なし)
        end
        cont = E(t+1, W*rho/q)                       # 生存分岐の条件付き未来スコア (1/q 補償込み)
        return meas + q*cont + (1-q)*0               # 生存 q で未来、終了 1-q で未来 0
    end
    return E(0, 1//1)
end

deterministic_path_sum(h, rho, N) = sum((h*rho^t) for t in 0:N-1; init=0//1)
annuity_closed(h, rho, N) = h*(1-rho^N)/(1-rho)

@testset "FE->CG bridge: Russian-roulette light-path estimator is unbiased over exact RR tree" begin
    h, rho = 1//1, 1//2

    # N=1: RR 判定は一度もなく、測定 h のみ。
    @test rr_expected_score(1, 1//2, rho, h) == h

    # N=3, q=1/2 の全 RR 分岐:
    # (1-q) で t0 後終了 / q(1-q) で t1 後終了 / q^2 で t2 まで生存・強制終了。
    # 各スコア h, h+hρ/q, h+hρ/q+hρ^2/q^2 の確率重み和 = h(1+ρ+ρ^2)=7/4。
    @test rr_expected_score(3, 1//2, rho, h) == 7//4
    @test deterministic_path_sum(h, rho, 3) == 7//4
    @test annuity_closed(h, rho, 3) == 7//4

    # 一般 N,q,ρ,h: RR 期待値は q (生存確率) によらず決定論経路和=有限年金 PV に一致。
    for N in 1:5, q in (1//2, 3//4, 1//1), ρ in (1//2, 2//3), hh in (1//1, 3//10)
        @test rr_expected_score(N, q, ρ, hh) == deterministic_path_sum(hh, ρ, N)
        @test rr_expected_score(N, q, ρ, hh) == annuity_closed(hh, ρ, N)
        @test deterministic_path_sum(hh, ρ, N) == hh*(1-ρ^N)/(1-ρ)
    end

    # q=1 (RR 終了なし・補償重み 1) でも同じ。
    @test rr_expected_score(4, 1//1, 2//3, 3//10) == annuity_closed(3//10, 2//3, 4)

    # 有限年金 h(1-ρ^N)/(1-ρ) は無限ホライズンの永久債/resolvent h/(1-ρ) (ρ=1/2,h=1 で 2) 未満。
    @test annuity_closed(1, 1//2, 10) < 1/(1-1//2)

    @printf("RR light-path bridge: E[C_RR]=h sum rho^t = annuity h(1-rho^N)/(1-rho), q-independent (1/q compensates survival); N=3 rho=1/2 -> %s vs perpetuity/resolvent 2\n",
            string(annuity_closed(1, 1//2, 3)))
end
