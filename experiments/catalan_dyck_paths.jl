# julia --startup-file=no experiments/catalan_dyck_paths.jl
# Catalan 数 C_n と Dyck 経路 (平衡括弧・反射原理の帰着) の exact core。
# C_n = (1/(n+1)) binom(2n,n),  C_0=1,  C_{n+1}=C_n * 2(2n+1)/(n+2)。
# n 個の上昇/下降でどの接頭辞でも下降が上昇を超えない Dyck 経路 (平衡括弧) の個数。
# ballot_theorem.jl が「A が常に厳密リード」の確率 (a-b)/(a+b) なのに対し、Catalan は
# 同点に戻る・接頭辞で非負の組合せ論的计数 (反射原理の別表現)。coupon/birthday/derangement と並ぶ古典組合せ。
using Test, Printf

catalan(n) = binomial(2n, n) // (n + 1)

function catalan_recurrence(N)
    C = Dict{Int,Rational}(0 => 1//1)
    for k in 0:(N-1)
        C[k+1] = C[k] * (2*(2k+1)) / (k+2)   # Rational * Int / Int -> Rational
    end
    return C
end

@testset "Catalan numbers: Dyck path counts and recurrence" begin
    # 厳密値 C0..C5 = 1,1,2,5,14,42。
    @test [catalan(n) for n in 0:5] == [1, 1, 2, 5, 14, 42]

    # 漸化式が閉形式と一致。
    C = catalan_recurrence(6)
    for n in 0:6
        @test C[n] == catalan(n)
    end
    @test C[3] == 5
    @test C[4] == 14

    # n=3: 3 対の平衡括弧 (Dyck 経路) は 5 通り。
    @test catalan(3) == 5

    # 単調増加 (C_{n+1}>C_n for n>=1)。
    @test catalan(4) > catalan(3) > catalan(2)

    # ballot との対比: Catalan は a=b=n の同点・非負経路の计数で、
    # 厳密リードの ballot 確率 (a>b) とは別の反射原理の帰着。

    @printf("Catalan: C0..C5 = %s; recurrence matches closed form 2(2n+1)/(n+2); n=3 Dyck paths=%s\n",
            string([catalan(n) for n in 0:5]), string(catalan(3)))
end
