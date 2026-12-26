# julia --startup-file=no experiments/st_petersburg_paradox.jl
# St Petersburg パラドックス (期待利得の無限大と効用による解決) の exact core。
# 公正コインで初めて表が出るまで n 回目なら 2^n を支払う。P(n)=(1/2)^n,
# 各 n の期待利得 = (1/2)^n 2^n = 1 で無限和は発散するが、人は大きな額を払わない。
# Bernoulli の対数効用 (限界効用逓減) が古典的解決。CARA/prospect/Kelly の
# 効用・成長スレッドと接続するが、ここは「無限 EV ゲームの有限切り捨て和」を厳密検算する。
using Test, Printf

toss_prob(n) = (1//2)^n          # 初表が n 回目 (n-1 裏, n 表)
payout(n) = 2^n
ev_term(n) = toss_prob(n) * payout(n)
truncated_ev(N) = sum(ev_term, 1:N)
tail_all_tails(N) = (1//2)^N     # 最初の N 回がすべて裏 (ゲームが N より後まで続く)

@testset "St Petersburg: divergent EV series, finite truncation exact" begin
    # 各 n の期待利得はちょうど 1。
    for n in 1:4
        @test ev_term(n) == 1
        @test toss_prob(n) * payout(n) == 1
    end

    # 有限 N 切り捨て期待値 = N (無限和の各項が 1 なので N までの和)。
    @test truncated_ev(1) == 1
    @test truncated_ev(2) == 2
    @test truncated_ev(3) == 3
    @test truncated_ev(4) == 4

    # 確率の整合: Σ_{n=1}^N (1/2)^n = 1 - (1/2)^N (残りは N 回すべて裏)。
    for N in (1, 2, 3, 4)
        s = sum(toss_prob, 1:N)
        @test s == 1 - tail_all_tails(N)
    end
    @test tail_all_tails(3) == 1//8
    @test sum(toss_prob, 1:3) == 7//8

    # 無限和は各項 1 が無限に続き有限の期待利得に収束しない (概念的発散)。
    # 対数効用 log(w+2^n) の凹性が高額支払いの効用を抑え、有限の確実性等価を与える
    # (Bernoulli)。この exact core では発散する EV 系列の有限和・確率構造のみ固定する。

    @printf("St Petersburg: P(n)=(1/2)^n, payout=2^n, EV term=%s each; truncated EV N=1..4 = %s,%s,%s,%s (diverges as N); tail beyond 3 = %s\n",
            string(ev_term(1)), string(truncated_ev(1)), string(truncated_ev(2)),
            string(truncated_ev(3)), string(truncated_ev(4)), string(tail_all_tails(3)))
end
