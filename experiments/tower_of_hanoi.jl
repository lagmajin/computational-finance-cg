# julia --startup-file=no experiments/tower_of_hanoi.jl
# Tower of Hanoi (再帰パズル) の最小手数 exact core。
# 3 本の柱とサイズの異なる n 枚の円盤。合法手 (小さい円盤の上に大きい円盤を置かない) で
# 全円盤を移す最小手数 H(n) は H(1)=1, H(n)=2H(n-1)+1、閉形式 H(n)=2^n-1。
# quicksort_expected_comparisons / derangement / catalan / nim_game と並ぶ再帰・離散古典。
# 状態列挙ではなく漸化式と閉形式の一致を exact Int で検証。
using Test, Printf

hanoi_rec(n) = n == 1 ? 1 : 2*hanoi_rec(n-1) + 1
hanoi_closed(n) = 2^n - 1

@testset "Tower of Hanoi: minimal moves recurrence and closed form" begin
    # 有名な小さい値。
    @test hanoi_closed(1) == 1
    @test hanoi_closed(2) == 3
    @test hanoi_closed(3) == 7
    @test hanoi_closed(4) == 15
    @test hanoi_closed(8) == 255

    # 漸化式と閉形式が n=1..10 で一致。
    for n in 1:10
        @test hanoi_rec(n) == hanoi_closed(n)
    end

    # 追加する円盤1枚で手数は 2 倍+1 (再帰構造)。
    @test hanoi_rec(5) == 2*hanoi_rec(4) + 1

    @printf("Hanoi: H(n)=2H(n-1)+1=2^n-1; n=1..10 recurrence==closed, H(8)=%s moves\n",
            string(hanoi_closed(8)))
end
