# julia --startup-file=no experiments/rao_blackwell_conditioning.jl
# Rao-Blackwellization / conditional Monte Carlo の exact core。
# 金融の MC 価格推定（条件付き期待値で分散削減）と同じ構造で、CG のパストレースでも
# 「解析的に積分できる部分を条件付き期待値で畳む」と分散が下がる。
# 例: 可視性/BSDF の一部を条件付きで平均化、陰影の局所積分、同一 hit の期待寄与で置換。
# 不偏性は保ったまま Var(E[X|Y]) = Var(X) - E[Var(X|Y)] <= Var(X)。
using Test, Printf

# 離散同時分布テーブル: rows of (y, x, p)
expectation_joint(rows, f) = sum(r.p * f(r.y, r.x) for r in rows)

function conditional_mean(rows, y0)
    num = sum(r.p * r.x for r in rows if r.y == y0)
    den = sum(r.p for r in rows if r.y == y0)
    return num / den
end

function conditional_var(rows, y0)
    mu = conditional_mean(rows, y0)
    num = sum(r.p * (r.x - mu)^2 for r in rows if r.y == y0)
    den = sum(r.p for r in rows if r.y == y0)
    return num / den
end

@testset "Rao-Blackwell / conditional Monte Carlo variance reduction" begin
    # Toy: Y は可視性/光源状態（解析的に扱える条件）、X はその下での寄与。
    # Y=shadow (p=0.5): X は 0 か 0.2（局所揺らぎ）
    # Y=lit    (p=0.5): X は 0.8 か 1.2
    rows = [
        (y=:shadow, x=0.0, p=0.25),
        (y=:shadow, x=0.2, p=0.25),
        (y=:lit,    x=0.8, p=0.25),
        (y=:lit,    x=1.2, p=0.25),
    ]

    mu_x = expectation_joint(rows, (y, x) -> x)
    var_x = expectation_joint(rows, (y, x) -> (x - mu_x)^2)
    @test isapprox(mu_x, 0.55; atol=1e-12)
    @test isapprox(var_x, 0.2275; atol=1e-12)

    # 条件付き期待値 Z = E[X|Y]
    z_shadow = conditional_mean(rows, :shadow)
    z_lit = conditional_mean(rows, :lit)
    @test isapprox(z_shadow, 0.1; atol=1e-12)
    @test isapprox(z_lit, 1.0; atol=1e-12)

    # 不偏性: E[Z] = E[E[X|Y]] = E[X]
    mu_z = 0.5 * z_shadow + 0.5 * z_lit
    @test isapprox(mu_z, mu_x; atol=1e-12)

    # 分散削減: Var(Z) <= Var(X)
    var_z = 0.5 * (z_shadow - mu_z)^2 + 0.5 * (z_lit - mu_z)^2
    @test isapprox(var_z, 0.2025; atol=1e-12)
    @test var_z < var_x

    # 全分散の法則: Var(X) = E[Var(X|Y)] + Var(E[X|Y])
    v_shadow = conditional_var(rows, :shadow)
    v_lit = conditional_var(rows, :lit)
    ev_var = 0.5 * v_shadow + 0.5 * v_lit
    @test isapprox(v_shadow, 0.01; atol=1e-12)
    @test isapprox(v_lit, 0.04; atol=1e-12)
    @test isapprox(ev_var, 0.025; atol=1e-12)
    @test isapprox(var_x, ev_var + var_z; atol=1e-12)

    # 削減量は「条件内の揺らぎ」E[Var(X|Y)] ぶんだけ。
    @test isapprox(var_x - var_z, ev_var; atol=1e-12)

    # 2) X が Y で完全に決まる場合: Z=E[X|Y]=X なので削減なし（条件内分散が 0）。
    rows_det = [
        (y=:a, x=2.0, p=0.5),
        (y=:b, x=8.0, p=0.5),
    ]
    mu_d = expectation_joint(rows_det, (y, x) -> x)
    var_d = expectation_joint(rows_det, (y, x) -> (x - mu_d)^2)
    var_zd = 0.5 * (2.0 - mu_d)^2 + 0.5 * (8.0 - mu_d)^2
    ev_vd = 0.5 * conditional_var(rows_det, :a) + 0.5 * conditional_var(rows_det, :b)
    @test isapprox(var_zd, var_d; atol=1e-12)
    @test isapprox(ev_vd, 0.0; atol=1e-12)

    # 3) 条件が無情報（X と独立）なら削減なし。
    rows_ind = [
        (y=:a, x=1.0, p=0.25),
        (y=:a, x=3.0, p=0.25),
        (y=:b, x=1.0, p=0.25),
        (y=:b, x=3.0, p=0.25),
    ]
    mu_i = expectation_joint(rows_ind, (y, x) -> x)
    var_i = expectation_joint(rows_ind, (y, x) -> (x - mu_i)^2)
    z_a = conditional_mean(rows_ind, :a)
    z_b = conditional_mean(rows_ind, :b)
    var_zi = 0.5 * (z_a - mu_i)^2 + 0.5 * (z_b - mu_i)^2
    @test isapprox(z_a, mu_i; atol=1e-12)
    @test isapprox(z_b, mu_i; atol=1e-12)
    @test isapprox(var_zi, 0.0; atol=1e-12)
    @test isapprox(var_i, 1.0; atol=1e-12) # 分散は全部 X|Y 内に残る

    @printf("Rao-Blackwell: E[X]=%.3f Var(X)=%.4f -> Var(E[X|Y])=%.4f (gain=%.4f=E[Var(X|Y)]), det case Var->0, independent case no gain\n",
            mu_x, var_x, var_z, ev_var)
end
