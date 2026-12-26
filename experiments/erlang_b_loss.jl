# julia --startup-file=no experiments/erlang_b_loss.jl
# Erlang B (M/M/c/c 損失系) のブロッキング確率 exact core。
# c サーバ・待ち行列なし・到着 λ・処理 μ, ρ=λ/μ (Erlang)。
#   B(c,ρ) = (ρ^c / c!) / (Σ_{k=0}^{c} ρ^k / k!)
# Erlang B 漸化式 B(0)=1, B(c)=ρ B(c-1)/(c + ρ B(c-1))。
# M/M/1 (mm1_queue.jl) が待ち行列ありの遅延系 L=ρ/(1-ρ) なら、Erlang B は
# 待てずに失われる損失系 (電話交換・GPU/並列サービス容量・パイロット同時実行枠)。
using Test, Printf

fact(n) = prod(1:n; init=1)

function erlang_b_formula(c, rho)
    terms = [rho^k / fact(k) for k in 0:c]
    return terms[end] / sum(terms)   # k=c 項 / 全和
end

function erlang_b_recursion(c, rho)
    B = 1//1
    for s in 1:c
        B = rho*B / (s + rho*B)
    end
    return B
end

@testset "Erlang B: loss blocking probability, servers vs load" begin
    rho = 1//1

    # c=1, ρ=1: B=ρ/(1+ρ)=1/2。
    @test erlang_b_formula(1, rho) == 1//2
    @test erlang_b_recursion(1, rho) == 1//2

    # c=2, ρ=1: 項 1, 1, 1/2 -> (1/2)/(5/2)=1/5。
    @test erlang_b_formula(2, rho) == 1//5
    @test erlang_b_recursion(2, rho) == 1//5

    # 漸化式と閉形式は c を通じて一致。
    for c in 1:5
        @test erlang_b_recursion(c, rho) == erlang_b_formula(c, rho)
    end

    # サーバ増でブロッキング低下 (固定負荷)。
    @test erlang_b_formula(3, rho) < erlang_b_formula(2, rho) < erlang_b_formula(1, rho)

    # 負荷 ρ 増でブロッキング上昇 (固定 c=2): ρ=2 で 2/5 > 1/5。
    @test erlang_b_formula(2, 2//1) == 2//5
    @test erlang_b_formula(2, 2//1) > erlang_b_formula(2, 1//1)

    # 低負荷 ρ→0 で B→0 (c>=1)。
    @test erlang_b_formula(2, 1//100) < erlang_b_formula(2, 1//1)

    @printf("Erlang B: rho=%s B(1)=%s B(2)=%s B(3)=%s; rho=2,c=2 -> %s (loss system, no waiting; distinct from M/M/1 delay)\n",
            string(rho), string(erlang_b_formula(1,rho)), string(erlang_b_formula(2,rho)),
            string(erlang_b_formula(3,rho)), string(erlang_b_formula(2,2//1)))
end
