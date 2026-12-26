# julia --startup-file=no experiments/nim_game.jl
# Nim (組合せゲーム) の必勝戦略 / nim-sum exact core。
# 複数の山から交互に1山を選び任意個を取る通常プレイ (最後の手番が勝ち)。
# nim-sum = 各山サイズの XOR。位置が負け (P-position) なら nim-sum=0、勝ちなら非0。
# X≠0 なら (h xor X)<h となる山 h が存在し、h を h xor X に減らすと XOR=0 の負け位置へ移る。
# 小さい山サイズで全位置 enumeration して定理を検証。
# 非協力ゲームの Nash/PD/Cournot/Hawk-Dove (戦略的均衡) とは別の、完全情報・不偏組合せゲーム。
# XOR/パリティは hamming_code のシンドロームと同じビット演算。Sprague-Grundy の基礎。
using Test, Printf

nim_sum(heaps) = reduce(xor, heaps)

function has_move_to_zero(heaps, X)
    for h in heaps
        target = xor(h, X)
        if target < h
            return true
        end
    end
    return false
end

@testset "Nim: XOR nim-sum P-positions and winning moves" begin
    # 代表的な負け位置 (XOR=0)。
    @test nim_sum([1, 2, 3]) == 0
    @test nim_sum([1, 1]) == 0
    @test nim_sum([2, 2]) == 0

    # 勝ち位置 [3,4,5]: X=2、山3 を 3 xor 2=1 に減らすと [1,4,5] は XOR 0。
    @test nim_sum([3, 4, 5]) == 2
    X = nim_sum([3, 4, 5])
    @test has_move_to_zero([3, 4, 5], X) == true
    h = 3
    target = xor(h, X)
    @test target == 1
    @test nim_sum([target, 4, 5]) == 0

    # 全 enumeration (3山, 各0..3): X=0 は負け (ゼロへの手なし)、X≠0 はゼロへの手あり。
    for a in 0:3, b in 0:3, c in 0:3
        heaps = [a, b, c]
        X = nim_sum(heaps)
        can_move = has_move_to_zero(heaps, X)
        @test (X != 0) == can_move
        @test (X == 0) == !can_move
    end

    @printf("Nim: nim-sum=XOR; [1,2,3] XOR=0 (P), [3,4,5] XOR=2 move heap3->1 gives [1,4,5] XOR=0; exhaustive 0..3 heaps verify P iff XOR=0\n")
end
