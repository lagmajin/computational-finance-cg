# julia --startup-file=no experiments/eoq_batch_size.jl
# EOQ (Economic Order Quantity / Wilson ロットサイズ) の exact core。
# 固定段取/発注コスト S と単位在庫維持コスト H のトレードオフ:
#   関連コスト/時間 C(Q) = (D/Q) S + (Q/2) H,   最適 Q* = sqrt(2 D S / H)。
# 最適点で段取コスト = 維持コスト、最小コスト TC*=sqrt(2 D S H)。sqrt 則は
# Neyman/MLMC の sqrt(v/c) 配分・パイロット固定費 vs サンプル費用 (pilot_cost.jl,
# history_step_budget.jl) と同じ「固定費と可変費の最適バッチ」の OR 古典。
using Test, Printf

eoq_cost(D, S, H, Q) = D*S/Q + Q*H*(1//2)
eoq_qstar_sq(D, S, H) = 2*D*S/H          # (Q*)^2; sqrt は Float 参照 (Rational sqrt 非厳密)
eoq_qstar(D, S, H) = sqrt(Float64(2*D*S/H))

@testset "EOQ/Wilson batch size: setup vs holding tradeoff" begin
    # D=2/時間, S=3/回, H=3/単位/時間: 2DS/H=4 -> Q*=2, TC*=6。
    D, S, H = 2, 3, 3
    @test eoq_qstar_sq(D, S, H) == 4
    @test isapprox(eoq_qstar(D, S, H), 2.0; atol=1e-12)

    # 最適 Q=2 で段取コスト DS/Q=3、維持 QH/2=3 が等しく、合計 6。
    Q = 2
    setup = D*S/Q
    holding = Q*H*(1//2)
    @test setup == 3
    @test holding == 3
    @test setup == holding
    @test eoq_cost(D, S, H, Q) == 6
    @test eoq_cost(D, S, H, Q) == sqrt(2*D*S*H)   # TC*=sqrt(36)=6

    # 前後のバッチ Q=1,4 は同じ 15/2=7.5 で最適 6 より高い (凸なロットコスト)。
    @test eoq_cost(D, S, H, 1) == 15//2
    @test eoq_cost(D, S, H, 4) == 15//2
    @test eoq_cost(D, S, H, 1) > eoq_cost(D, S, H, Q)
    @test eoq_cost(D, S, H, 4) > eoq_cost(D, S, H, Q)

    # 固定費 S が増えると Q* は sqrt で増える (大きくまとめる)。
    @test eoq_qstar_sq(D, 12, H) > eoq_qstar_sq(D, S, H)
    # 維持費 H が増えると Q* は sqrt で減る (小さく頻繁に)。
    @test eoq_qstar_sq(D, S, 12) < eoq_qstar_sq(D, S, H)

    # パイロット/サンプリング解釈: 固定段取 S と 1 サンプル維持/廃棄 H の sqrt バッチ則。
    @printf("EOQ: D=%s S=%s H=%s -> Q*=sqrt(2DS/H)=%.2f, setup=holding=%s, TC*=%s; Q=1,4 cost=%s > optimum 6\n",
            string(D), string(S), string(H), eoq_qstar(D,S,H),
            string(setup), string(eoq_cost(D,S,H,Q)), string(eoq_cost(D,S,H,1)))
end
