# julia --startup-file=no experiments/cara_certainty_equivalent.jl
# 金融の効用/リスク回避: CARA (指数) 効用 U=-exp(-A X) の
# 確実性等価 (certainty equivalent) とリスクプレミアムをガウス分布で exact 検算。
# Kelly/log 成長 (kelly_ce_kl_optimum.jl) が対数効用なのに対し、CARA は
# 尾部・下振れを嫌う目的関数で、分散/ESS だけでなく安全側・頑健配分を使う理論的根拠。
using Test, Printf

# X ~ N(mu, sig2), CARA A>0。
# E[U] = -exp(-A mu + A^2 sig2/2)。
# CE = mu - A sig2/2, リスクプレミアム pi = mu - CE = A sig2/2。
cara_eu(mu, sig2, A) = -exp(-A*mu + 0.5*A^2*sig2)
cara_ce(mu, sig2, A) = mu - 0.5*A*sig2
risk_premium(mu, sig2, A) = 0.5*A*sig2

@testset "CARA certainty equivalent and risk premium" begin
    mu, sig2, A = 1.0, 0.25, 2.0
    EU = cara_eu(mu, sig2, A)
    CE = cara_ce(mu, sig2, A)
    pi = risk_premium(mu, sig2, A)

    @test isapprox(pi, 0.25; atol=1e-12)
    @test isapprox(CE, 0.75; atol=1e-12)
    @test isapprox(mu - CE, pi; atol=1e-12)
    # CE での効用が期待効用と一致 (確実な CE がギャンブルと同じ効用)。
    @test isapprox(-exp(-A*CE), EU; rtol=1e-12)
    @test isapprox(EU, -exp(-1.5); atol=1e-10)

    # リスク回避 A または分散 sig2 が増えるとプレミアムは単調増加。
    @test risk_premium(1, 1, 4) > risk_premium(1, 1, 1)
    @test risk_premium(1, 1, 1) > risk_premium(1, 0.25, 1)
    # A->0 (リスク中立) で CE=mu, pi=0。
    @test isapprox(cara_ce(mu, sig2, 1e-12), mu; atol=1e-10)
    @test isapprox(risk_premium(mu, sig2, 1e-12), 0.0; atol=1e-10)

    @printf("mu=%.2f sig2=%.2f A=%.1f: CE=%.4f pi=%.4f E[U]=%.5f\n",
            mu, sig2, A, CE, pi, EU)
end
