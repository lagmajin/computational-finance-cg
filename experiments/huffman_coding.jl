# julia --startup-file=no experiments/huffman_coding.jl
# Huffman 最適接頭辞符号の exact core (情報理論/ソース符号化)。
# 確率 p の小さい2符号を併合する貪欲法で平均符号長を最小化する。最適符号長 L* は
# エントロピー H <= L* < H+1 を満たし、完全2分木では Kraft 等式 sum 2^{-l}=1。
# kelly_ce_kl_optimum.jl / ce_mixture_update.jl の KL/交差エントロピー・Gibbs と同じ
# 情報理論ファミリーだが、ここは整数符号長・併合演算・Kraft の厳密 Rational 検算。
using Test, Printf

weighted_length(probs, lengths) = sum(probs[i]*lengths[i] for i in eachindex(probs))
kraft_sum(lengths) = sum(1//(2^l) for l in lengths)   # 2^{-l}, Rational

@testset "Huffman: optimal prefix code length, Kraft, merge arithmetic" begin
    # 標準的な例: A=.4, B=.3, C=.2, D=.1。Huffman 併合:
    #   D(.1)+C(.2)=.3;  B(.3)+CD(.3)=.6;  A(.4)+BCD(.6)=1.0。
    p = [2//5, 3//10, 1//5, 1//10]
    # 対応する最適符号長 (A=1, B=2, C=3, D=3)。
    lengths = [1, 2, 3, 3]

    # 併合の arithmetic (貪欲法が扱う重み)。
    @test 1//10 + 1//5 == 3//10
    @test 3//10 + 3//10 == 3//5
    @test 2//5 + 3//5 == 1

    # 平均符号長 L = 19/10。
    L = weighted_length(p, lengths)
    @test L == 19//10

    # Kraft 等式 (完全接頭辞符号): 1/2+1/4+1/8+1/8=1。
    @test kraft_sum(lengths) == 1

    # 符号長は確率の逆順 (高確率 A が最短)。
    @test lengths[1] < lengths[2] <= lengths[3]
    @test p[1] == maximum(p)

    # エントロピー境界 H <= L < H+1 は Float/log 参照 (H は対数)。ここでは L=1.9 のみ exact。
    # 別の単純分布でも加重平均が確率和 1 のもとで計算できる。
    p2 = [1//2, 1//2]
    l2 = [1, 1]
    @test weighted_length(p2, l2) == 1
    @test kraft_sum(l2) == 1

    @printf("Huffman: probs=(2/5,3/10,1/5,1/10) lengths=(1,2,3,3); merge .1+.2=.3, +.3=.6, +.4=1; E[L]=%s, Kraft=%s (optimal prefix code)\n",
            string(L), string(kraft_sum(lengths)))
end
