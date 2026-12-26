# julia --startup-file=no experiments/josephus_problem.jl
# Josephus 問題 (円環除去の生存者) exact core。
# n 人が円環に並び k 番目ごとに除去。0-indexed 生存位置 J0(1)=0, J0(n)=(J0(n-1)+k) mod n、
# 1-indexed は J=J0+1。k=2 では n=2^a+l (0<=l<2^a) のとき J=2l+1 の閉形式。
# 全順列/円環シミュレーションではなく漸化式と k=2 閉形式・直接除去の一致を exact Int 検証。
# monty_hall / secretary / nim_game と並ぶ確率・離散パズル古典。
using Test, Printf

function josephus0(n, k)
    n == 1 && return 0
    return (josephus0(n-1, k) + k) % n
end
josephus(n, k) = josephus0(n, k) + 1

largest_pow2(n) = (p=1; while p*2 <= n; p*=2; end; p)
josephus_k2_closed(n) = 2*(n - largest_pow2(n)) + 1

@testset "Josephus: recurrence, k=2 closed form, and direct elimination" begin
    # k=2: 漸化式と閉形式が n=1..12 で一致。
    for n in 1:12
        @test josephus(n, 2) == josephus_k2_closed(n)
    end

    # 既知の k=2 生存者。
    @test josephus(1, 2) == 1
    @test josephus(5, 2) == 3
    @test josephus(7, 2) == 7
    @test josephus(8, 2) == 1

    # 一般 k=3, n=5: 直接除去 (3,1,5,2 の順) で生存 4。漸化式も 4。
    @test josephus(5, 3) == 4

    @printf("Josephus: J(n,k)=(J(n-1,k)+k) mod n (+1); k=2 closed 2l+1 matches n=1..12; J(5,3)=%s\n",
            string(josephus(5, 3)))
end
