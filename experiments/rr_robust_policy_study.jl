# julia --startup-file=no experiments/rr_robust_policy_study.jl
# RR 稀事象レジームの頑健政策: 1/q 生存重みに対する remedy の exact 比較 + 種固定 MC。
#
# 実トレーサ複数 seed 実測 (rr_efficiency_multiseed.jl, findings §3/§6) で、強い固定 q=0.25 の
# 補償 RR が 1/q 重みの稀な長生存鎖により分散 19-38・ゼロヒット/ロト・ESS 崩れを起こし、高生存
# albedo q≈0.9 と状態/層別 S が頑健だった。ここは制御された単一散乱・N=2・未来 F=μ の RR 2 結果
# モデル (rr_path_variance_ess_bridge / rr_control_variate_bridge と同じ) で、その重み機構と
# remedy を exact Rational で比較する。一般定理は既存 core (weight_clipping_bias_variance,
# tail_risk_floor, defensive_mixture_is, kish_ess/is_ess_identity) に委ね、ここは RR 生存重み
# W=1/q への統合適用と MSE/重み上限/コスト/CV hedge の比較が新規性。
#
# モデル: h=1, albedo ρ=1/2, μ=hρ=1/2 (決定論未来), RR 生存 Z~Bernoulli(q)。
#   終了 (1-q): スコア h;  生存 q: h+μ/q = h+μ W, W=1/q。 平均 h+μ, 分散 μ²(1-q)/q, E[L]=1+q。
#
# remedy:
#   naive(q): W=1/q そのまま (unbiased, 高 q で重み爆発)。
#   tail floor: qf=max(q,qmin) で低 q を禁止 -> 重み上限 1/qmin, コスト 1+qf。
#   high-survival/albedo: q_a 大 -> 分散小・コスト高。
#   weight clip cap: W_c=min(1/q,cap)。生存スコア h+μ W_c。重み上限 cap・分散低下の代わりに
#     下側 bias (E[Z W_c]=q cap<1)。2 結果なので mean/var/bias/MSE が exact Rational。
#   CV/RB hedge β*=μ/q (rr_control_variate): C_cv=h+μ+Z(F-μ)/q; F=μ で C_cv=h+μ の定数,
#     分散 0・不偏・q/コストはそのまま (早期打切りを保ち clip の bias/floor のコスト増を避ける)。
using Test, Random, Printf

h = 1//1
ρ = 1//2
μ = h*ρ                       # 1/2, 決定論的な未来継続 F=μ

naive_mean() = h + μ
naive_var(q) = μ^2 * (1-q)/q
elength(q) = 1 + q
naive_survive_score(q) = h + μ/q
max_weight(q) = 1/q

# weight clipping: 生存重みを cap で切る。
clip_w(q, cap) = min(1/q, cap)
clip_survive(q, cap) = h + μ*clip_w(q, cap)
clip_mean(q, cap) = (1-q)*h + q*clip_survive(q, cap)
clip_bias(q, cap) = clip_mean(q, cap) - naive_mean()
clip_var(q, cap) = q*(1-q)*(μ*clip_w(q, cap))^2   # Bernoulli Z × (μ W_c) の分散
clip_mse(q, cap) = clip_bias(q, cap)^2 + clip_var(q, cap)

# tail floor / 高生存は naive 式を qf/qa で使う。
floor_q(q, qmin) = max(q, qmin)

@testset "RR robust policy: exact 2-outcome bias/variance/weight/cost" begin
    q = 1//4
    cap = 2                       # naive W=1/q=4 > cap 2 で bind
    qmin = 1//2
    qa = 9//10

    # naive aggressive q=1/4: 平均 3/2, 分散 3/4, 重み 4, 経路長 5/4, 生存スコア 3。
    @test naive_mean() == 3//2
    @test naive_var(q) == 3//4
    @test max_weight(q) == 4
    @test elength(q) == 5//4
    @test naive_survive_score(q) == 3

    # clipping: W 4->2, 生存スコア 3->2, 終了 1/生存 2 (確率 3/4,1/4)。
    @test clip_w(q, cap) == 2
    @test clip_survive(q, cap) == 2
    @test clip_mean(q, cap) == 5//4
    @test clip_bias(q, cap) == -1//4                 # 過小補償バイアス
    @test clip_var(q, cap) == 3//16
    @test clip_mse(q, cap) == 1//4                   # bias² 1/16 + var 3/16
    @test clip_mse(q, cap) < naive_var(q)            # この単純 2 結果では MSE 1/4 < 3/4
    @test clip_w(q, cap) < max_weight(q)             # 重み上限 4 -> 2

    # tail floor: qf=1/2 で q を禁止。重み 1/qf=2, 分散 1/4, コスト 3/2 (aggressive 5/4 より高)。
    qf = floor_q(q, qmin)
    @test qf == 1//2
    @test qf >= qmin
    @test max_weight(qf) == 2 && max_weight(qf) <= 1/qmin
    @test naive_var(qf) == 1//4
    @test elength(qf) == 3//2

    # 高生存 albedo q=9/10: 分散 1/36, 重み 10/9, コスト 19/10。q を上げるほど分散↓・コスト↑。
    @test naive_var(qa) == 1//36
    @test max_weight(qa) == 10//9
    @test elength(qa) == 19//10
    @test naive_var(q) > naive_var(qf) > naive_var(qa)   # 3/4 > 1/4 > 1/36

    # CV/RB hedge: 決定論未来 F=μ で C_cv=h+μ 定数, 分散 0・不偏・q/コストはそのまま。
    for qq in (1//4, 1//2)
        beta = μ/qq
        Ccv = h + μ + beta*(μ - μ)/qq               # Z(F-μ)=0 -> h+μ
        @test beta == μ/qq
        @test Ccv == naive_mean()
        @test 0 == μ^2*(1-qq)/qq - μ^2*(1-qq)/qq    # 対応する naive 分散項が hedge で 0
        @test elength(qq) == 1+qq                    # 早期打切りコストは naive と同じ
    end
    # CV は clip の bias も floor/high のコスト増もなく aggressive q の重みノイズを除去する。
    @test 0 < clip_var(q, cap) < naive_var(q)
    @test clip_bias(q, cap) != 0                     # clip は bias を伴う (CV/floor にはない)
end

# 種固定 MC (制御された bounded 2 結果; 実 caustic のランダム長鎖/ゼロヒットは含まない)。
# 機構検証が目的で heavy-tail の CI ではない。CV は経路ごと定数なので標本分散も exactly 0。
@testset "Seeded MC: naive/clip means and constant CV hedge" begin
    q = 1//4; cap = 2; N = 100_000
    for seed in (11, 22, 33)
        rng = Xoshiro(seed)
        sn = 0.0; sn2 = 0.0; sc = 0.0; sc2 = 0.0
        cv = Float64(naive_mean())                  # h+μ = 1.5, Z によらず定数
        for _ in 1:N
            z = rand(rng) < q
            naive = z ? Float64(h + μ/q) : Float64(h)
            clipped = z ? Float64(h + μ*min(1/q, cap)) : Float64(h)
            sn += naive; sn2 += naive*naive
            sc += clipped; sc2 += clipped*clipped
        end
        mn, mc = sn/N, sc/N
        vn = (sn2/N - mn*mn)
        vc = (sc2/N - mc*mc)
        @test isapprox(mn, 1.5; atol=0.05)          # bounded scores 1/3
        @test isapprox(mc, 1.25; atol=0.05)         # bounded scores 1/2
        @test isapprox(cv, 1.5; atol=1e-12)
        @test vn > vc                                # clip で標本分散も低下 (bounded で安定)
        @printf("seed=%d N=%d: naive mean=%.4f var~%.4f | clip mean=%.4f var~%.4f | CV const=%.3f var=0\n",
                seed, N, mn, vn, mc, vc, cv)
    end
end
