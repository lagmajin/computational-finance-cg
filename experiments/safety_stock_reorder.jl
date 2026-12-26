# julia --startup-file=no experiments/safety_stock_reorder.jl
# 安全在庫と発注点 (reorder point) の exact core (連続レビュー・リードタイム需要)。
# EOQ (eoq_batch_size.jl) が確定的ロットサイズ、newsvendor (newsvendor_critical_fractile.jl)
# が単期間の過剰/不足コストなら、こちらは multi-period のリードタイム需要変動に対する
# バッファ SS=z σ_LT と ROP=d̄ L + SS。需要 iid で σ_LT=σ√L (L 固定)。
using Test, Printf

lead_demand(d, L) = d*L
lead_std(sigma, L) = sigma*sqrt(L)
safety_stock(z, sigma_LT) = z*sigma_LT
reorder_point(d, L, z, sigma) = lead_demand(d, L) + safety_stock(z, lead_std(sigma, L))

@testset "Safety stock / reorder point: lead-time buffer exact" begin
    # d=10/期, L=4 期, σ=3/期, z=2 (サービス率は z で指定; 正規 CDF は使わず Rational z)。
    d, L, sigma, z = 10, 4, 3, 2
    @test lead_demand(d, L) == 40
    # σ_LT = 3√4 = 6 (L は完全平方で Rational 厳密)。
    @test lead_std(sigma, L) == 6
    @test safety_stock(z, lead_std(sigma, L)) == 12
    @test reorder_point(d, L, z, sigma) == 52   # 40 + 12

    # リードタイムが長いほど σ_LT と安全在庫は増える (√L)。
    @test lead_std(sigma, 1) == 3
    @test lead_std(sigma, 4) > lead_std(sigma, 1)
    @test safety_stock(z, lead_std(sigma, 4)) > safety_stock(z, lead_std(sigma, 1))

    # サービス係数 z・需要変動 σ に単調。
    @test safety_stock(3, 6) > safety_stock(2, 6)
    @test safety_stock(2, 6) > safety_stock(2, 3)

    # 発注点 = 平均リード需要 + 安全在庫 (サイクル在庫 dL とバッファの分離)。
    @test reorder_point(d, L, z, sigma) == lead_demand(d, L) + safety_stock(z, lead_std(sigma, L))

    # EOQ/newsvendor との違い: ここはリードタイム中の変動を multi-period にバッファする。
    # 発注ロット Q*=sqrt(2DS/H) (eoq) と ROP は別の決定 (いくつ/いつ)。

    @printf("Safety stock: d=%s L=%s sigma=%s z=%s -> cycle dL=%s sigma_LT=%s SS=%s ROP=%s; SS scales sqrt(L), z, sigma\n",
            string(d), string(L), string(sigma), string(z),
            string(lead_demand(d,L)), string(lead_std(sigma,L)),
            string(safety_stock(z, lead_std(sigma,L))), string(reorder_point(d,L,z,sigma)))
end
