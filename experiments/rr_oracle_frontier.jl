# julia --startup-file=no experiments/rr_oracle_frontier.jl
# 補償付きロシアンルーレットの oracle 継続価値フロンティア。
# 幾何脱出モデル (1 バウンスで脱出確率 e、反射 s=1-e、脱出寄与 rho^r) で
# 継続価値 E[Z]=mu, 二次モーメント E[Z^2]=S は閉形式。
using Test, Printf

# 標準的な補償 RR: 生存 q で Z/q、打ち切り 0。平均は mu で不偏。
rr_var(S, mu, q) = S/q - mu^2
# 期待残存バウンス 1/e × 生存 q。
rr_cost(q, e) = q/e

@testset "Oracle RR efficiency frontier" begin
    rho = 9//10
    e = 3//10
    s = 1 - e
    mu = e*rho/(1 - s*rho)
    S = e*rho^2/(1 - s*rho^2)
    @test mu == 27//37
    @test S == 243//433

    # Var(q)*Cost(q) = (S/q - mu^2)(q/e) = (S - q mu^2)/e。
    for q in (1//1, 9//10, 1//2, 1//10)
        lhs = rr_var(S, mu, q) * rr_cost(q, e)
        rhs = (S - q*mu^2) / e
        @test lhs == rhs
    end

    # (S - q mu^2)/e は q に関して単調減少 (微分 -mu^2/e < 0)。
    # よって q=1 (RR なし) が Var*Cost 積を最小化し、q<1 は効率を悪化させる。
    p(q) = (S - q*mu^2) / e
    @test p(1//10) > p(1//2) > p(9//10) > p(1//1)
    @test p(1//1) == minimum(p, [1//10, 1//2, 9//10, 1//1])

    # ラグランジュ緩和の内点 q* = sqrt(S/(lambda * (1/e))) は
    # コスト制約下の停止点であって、効率積の改善ではない (lambda で q<1 になる)。
    lambda = 10
    qstar = sqrt(S / (lambda * (1/e)))
    @test qstar < 1
    @test rr_var(S, mu, qstar) * rr_cost(qstar, e) > p(1//1)

    @printf("mu=%s S=%s\n", string(mu), string(S))
    for q in (1//1, 9//10, 1//2, 1//10)
        @printf("  q=%s Var=%.6g Cost=%.4g Var*Cost=%.6g\n", string(q),
                Float64(rr_var(S, mu, q)), Float64(rr_cost(q, e)), Float64(p(q)))
    end
end
