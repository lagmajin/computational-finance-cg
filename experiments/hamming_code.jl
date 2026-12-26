# julia --startup-file=no experiments/hamming_code.jl
# Hamming(7,4) 誤り訂正符号 exact core (情報理論・チャネル符号化)。
# 4 データビット d1..d4 を 3 パリティ p1,p2,p4 付きの 7 ビット符号語へ (偶数パリティ)。
# 位置 1=p1,2=p2,3=d1,4=p4,5=d2,6=d3,7=d4。
#   p1=d1⊕d2⊕d4 (位置 1,3,5,7), p2=d1⊕d3⊕d4 (2,3,6,7), p4=d2⊕d3⊕d4 (4,5,6,7)。
# 受信語のシンドローム s1,s2,s4 は誤り位置の binary (s1 が LSB)。0 なら誤りなし、
# e=s1+2s2+4s4 が 1..7 ならその位置を反転して訂正。単一ビット誤りを必ず訂正できる。
# huffman_coding (ソース符号化=圧縮) と対になるチャネル符号化。冗長パリティによる誤り訂正は、
# MC/レンダリングのノイズ・分散とは別の「ビット/通信」側の冗長性と検査和の古典。
using Test, Printf

function hamming_encode(d)
    d1, d2, d3, d4 = d
    p1 = reduce(xor, (d1, d2, d4))
    p2 = reduce(xor, (d1, d3, d4))
    p4 = reduce(xor, (d2, d3, d4))
    return [p1, p2, d1, p4, d2, d3, d4]
end

function syndrome_index(r)
    s1 = reduce(xor, (r[1], r[3], r[5], r[7]))
    s2 = reduce(xor, (r[2], r[3], r[6], r[7]))
    s4 = reduce(xor, (r[4], r[5], r[6], r[7]))
    return s1 + 2*s2 + 4*s4
end

function hamming_decode(rx)
    rc = copy(rx)
    e = syndrome_index(rc)
    if e != 0
        rc[e] = 1 - rc[e]   # 誤り位置を反転
    end
    return rc[[3, 5, 6, 7]]
end

@testset "Hamming(7,4): all nibbles, valid codewords, single-error correction" begin
    for v in 0:15
        d = [(v>>3)&1, (v>>2)&1, (v>>1)&1, v&1]
        cw = hamming_encode(d)
        @test length(cw) == 7
        @test all(b -> b == 0 || b == 1, cw)
        @test syndrome_index(cw) == 0          # 正しい符号語はシンドローム 0
        @test hamming_decode(cw) == d          # 無誤りで復号

        for pos in 1:7                          # 全 7 位置の単一ビット誤り
            rx = copy(cw)
            rx[pos] = 1 - rx[pos]
            @test syndrome_index(rx) == pos     # シンドロームが誤り位置を指す
            @test hamming_decode(rx) == d       # 訂正して元データ復元
        end
    end

    # 具体例 d=[1,0,1,0] -> [p1,p2,d1,p4,d2,d3,d4]=[1,0,1,1,0,1,0]、位置5を反転。
    cw = hamming_encode([1, 0, 1, 0])
    @test cw == [1, 0, 1, 1, 0, 1, 0]
    rx = copy(cw); rx[5] = 1 - rx[5]
    @test syndrome_index(rx) == 5
    @test hamming_decode(rx) == [1, 0, 1, 0]

    @printf("Hamming(7,4): 16 nibbles -> valid codewords (syndrome 0); all 7 single-bit error positions corrected; example %s -> %s\n",
            string([1,0,1,0]), string(hamming_encode([1,0,1,0])))
end
