# julia --startup-file=no experiments/quicksort_expected_comparisons.jl
# ランダム化 quicksort の期待比較回数 exact core (乱択アルゴリズム解析)。
# pivot を一様ランダムに選ぶとき、n 要素の期待比較数 C_n は
#   C_0=C_1=0,  C_n = (n-1) + (2/n) sum_{j=0}^{n-1} C_j   (分割 n-1 回 + 左右の期待)。
# 閉形式 C_n = 2(n+1) H_n - 4n,  H_n=sum_{k=1}^n 1/k。
# 調和数 H_n は coupon collector (coupon_collector_coverage.jl) と同じで、
# 乱択・被覆・期待サンプル数の確率解析が MC/ランダム化と共通する。
using Test, Printf

harmonic(n) = sum(1//k for k in 1:n)

function quicksort_recurrence(N)
    C = Dict{Int,Rational}(0 => 0//1, 1 => 0//1)
    for m in 2:N
        C[m] = (m-1) + (2//m) * sum(C[j] for j in 0:(m-1))
    end
    return C
end

quicksort_formula(n) = 2*(n+1)*harmonic(n) - 4n

@testset "Randomized quicksort: expected comparisons exact" begin
    N = 6
    C = quicksort_recurrence(N)

    # 基底: 0,1 要素で比較なし。
    @test C[0] == 0
    @test C[1] == 0

    # 厳密値: n=2 -> 1, n=3 -> 8/3, n=4 -> 29/6。
    @test C[2] == 1
    @test C[3] == 8//3
    @test C[4] == 29//6

    # 漸化式と閉形式 2(n+1)H_n-4n が n=1..6 で一致。
    for n in 1:N
        @test C[n] == quicksort_formula(n)
    end

    # 単調増加 (要素が多いほど比較数は増える)。
    @test C[4] > C[3] > C[2] > C[1]

    # n log n スケール: 調和数 H_n ~ log n、係数 2。coupon collector の n H_n と同じ調和和。
    @test harmonic(4) == 25//12
    @test quicksort_formula(4) == 29//6

    @printf("Quicksort E[comparisons]: C2=%s C3=%s C4=%s; recurrence == 2(n+1)H_n-4n for n<=6; H4=%s (harmonic, same family as coupon collector)\n",
            string(C[2]), string(C[3]), string(C[4]), string(harmonic(4)))
end
