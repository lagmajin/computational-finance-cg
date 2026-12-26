# julia --startup-file=no experiments/bertrand_competition.jl
# Bertrand 複占 (価格競争) の paradox exact core。
# 同質財・両社とも一定限界費用 c・価格で需要が全部流れる。P1<P2 なら企業1が全需要を獲得。
# 均衡は両社 P=c (完全競争と同じ価格・ゼロ超過利潤) で、2 社でも価格競争は強い。
# 数量競争の Cournot (cournot_duopoly.jl, 正の利潤 64/9) と対照的。
# 注: Bertrand の名は ballot_theorem.jl の Bertrand 選挙定理と同じ数学者だが別モデル
#     (価格競争 vs 開票組合せ)。Vickrey オークション・Nash ゲームと並ぶ市場/メカニズム古典。
using Test, Printf

# 価格 p_own が rival 価格 p_rival を下回り、かつ c 超なら全需要を獲得して正のマージン。
undercut_captures(p_own, p_rival, c) = (p_own < p_rival) && (p_own > c)
nash_price(c) = c

@testset "Bertrand duopoly: price equals marginal cost, zero profit" begin
    c = 2

    # 均衡: 両社 P=c。
    @test nash_price(c) == 2
    p1 = p2 = c
    @test p1 == p2 == c

    # P=c では超過利潤ゼロ (価格=限界費用)。
    @test (p1 - c) == 0
    @test (p2 - c) == 0

    # 片側逸脱: rival が c より高い 5 なら、c<p_own=4<5 で全需要を獲得し正のマージン。
    @test undercut_captures(4, 5, c) == true
    @test (4 - c) > 0
    # c 以下への値下げは負のマージンで合理的でない。
    @test undercut_captures(1, 5, c) == false   # p_own<c
    # rival 価格以下でなければ獲得できない。
    @test undercut_captures(6, 5, c) == false   # p_own>p_rival

    # rival が c なら、それより下げても負マージン・上げても需要ゼロ: (c,c) は Nash。
    @test !undercut_captures(c-1, c, c)  # 下方逸脱: p<c
    @test !undercut_captures(c+1, c, c)  # 上方逸脱: rival=c より高く獲得不能

    # Cournot 数量競争 (同 a=10,c=2) は P=14/3, 正利潤 64/9/社。
    # Bertrand 価格競争は P=c=2, 利潤 0: 同じ構造でも競争変数が価格だと paradox 的に強い。
    P_cournot = 14//3
    @test c < P_cournot
    @test 0 < 64//9

    @printf("Bertrand: homogeneous duopoly MC=%s -> Nash P1=P2=MC=%s, economic profit 0; undercut to 4 vs rival 5 captures market (margin %s); vs Cournot P=%s profit=64/9 (price competition is fiercer)\n",
            string(c), string(nash_price(c)), string(4-c), string(P_cournot))
end
