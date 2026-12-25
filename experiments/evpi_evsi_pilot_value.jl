# julia --startup-file=no experiments/evpi_evsi_pilot_value.jl
# EVPI/EVSI (情報の期待価値) の exact core: パイロットを追加で打つ価値を意思決定として定式化する。
# 金融のリアルオプション/情報購入価値 (VOI) と同じ構造で、CG の適応パイロット配分・ゼロヒット深レベル
# (tail_risk_floor.jl, mlmc_pilot_zeros, pilot_misallocation_cost.jl) に対し「追加サンプルに払うコストは
# 誤配分/過信の減少で回収できるか」を prior 上の期待で評価する。
# DRO (dro_chi_square_ambiguity.jl) が曖昧さ半径で過信を罰するのに対し、EVPI/EVSI は情報取得で曖昧さを
# 減らす価値を与える。Bühlmann/Beta-Binomial の事前-事後更新とも同じ prior->posterior の流れ。
using Test, Printf

# 期待損失 (action a, state theta) under prior p(theta)。
expected_loss(p, loss_a) = sum(p[i] * loss_a[i] for i in eachindex(p))
bayes_action_loss(p, lossA, lossB) = min(expected_loss(p, lossA), expected_loss(p, lossB))
# 完全情報の期待価値: 状態が分かってから最良行動を選ぶ。
expected_loss_perfect_info(p, lossA, lossB) = sum(p[i] * min(lossA[i], lossB[i]) for i in eachindex(p))
evpi(p, lossA, lossB) = bayes_action_loss(p, lossA, lossB) - expected_loss_perfect_info(p, lossA, lossB)

# 2状態2信号の EVSI。signal likelihood P(s|theta) を与え、Bayes 更新後の事後で行動選択。
function posterior(p, likelihood_s_given_theta)
    # likelihood_s_given_theta[i] = P(s | theta_i)
    joint = [p[i] * likelihood_s_given_theta[i] for i in eachindex(p)]
    ps = sum(joint)
    return joint ./ ps, ps
end

function evsi_binary_signal(p, lossA, lossB, lik_s1, lik_s2)
    # lik_s1[i] = P(signal=1 | theta_i), lik_s2 = 1-lik_s1
    post1, ps1 = posterior(p, lik_s1)
    post2, ps2 = posterior(p, lik_s2)
    loss_with_signal = ps1 * bayes_action_loss(post1, lossA, lossB) + ps2 * bayes_action_loss(post2, lossA, lossB)
    return bayes_action_loss(p, lossA, lossB) - loss_with_signal, post1, post2, ps1, ps2
end

@testset "EVPI/EVSI exact core for pilot-sampling value" begin
    # 2状態: theta_R = rare/deep level is truly active, theta_S = shallow/inactive.
    # 2行動: A = nominal allocation (trust pilot zero-hit), B = conservative floor allocation.
    # 損失は「誤配分による MSE/コスト増分」の正規化単位。
    p = Rational{Int}[1//5, 4//5]  # prior: rare active 20%, inactive 80% (深いレベルの零ヒット事前)
    # state:          rare(active)  inactive
    lossA = Rational{Int}[10//1,      0//1]    # nominal: rare なら大損 (外れ値 0.725 型), inactive なら最良
    lossB = Rational{Int}[2//1,       1//1]    # conservative floor: 常に小さめの保険コスト

    @test expected_loss(p, lossA) == 2//1           # 0.2*10 + 0.8*0
    @test expected_loss(p, lossB) == 6//5           # 0.2*2  + 0.8*1 = 1.2
    @test bayes_action_loss(p, lossA, lossB) == 6//5 # prior では保守 B が良い

    # EVPI: 状態が分かれば rare->B(2), inactive->A(0) を選べる。
    @test expected_loss_perfect_info(p, lossA, lossB) == 2//5  # 0.2*2 + 0.8*0 = 0.4
    @test evpi(p, lossA, lossB) == 4//5                        # 1.2 - 0.4 = 0.8
    @test evpi(p, lossA, lossB) >= 0

    # EVPI 上界: 完全情報でも期待損失は負にならないので EVPI <= Bayes loss。
    @test evpi(p, lossA, lossB) <= bayes_action_loss(p, lossA, lossB)

    # 感度: rare の prior が小さいと nominal A が Bayes 最適になり、EVPI は別の値へ。
    p2 = Rational{Int}[1//20, 19//20] # rare 5%
    @test expected_loss(p2, lossA) == 1//2   # 0.05*10 = 0.5
    @test expected_loss(p2, lossB) == 21//20 # 0.05*2 + 0.95*1 = 1.05
    @test bayes_action_loss(p2, lossA, lossB) == 1//2  # 今度は nominal A
    @test expected_loss_perfect_info(p2, lossA, lossB) == 1//10 # 0.05*2 + 0.95*0
    @test evpi(p2, lossA, lossB) == 2//5    # 0.5 - 0.1 = 0.4

    # 2) EVSI: 1本の追加パイロット (Bernoulli hit) を信号にする。
    #    rare(active) なら hit 確率 q_R=1/2、inactive なら q_S=1/10。
    #    signal=hit(1) / no-hit(2)。
    qR = 1//2
    qS = 1//10
    lik_hit = Rational{Int}[qR, qS]
    lik_nohit = Rational{Int}[1 - qR, 1 - qS]

    v_evsi, post_hit, post_nohit, p_hit, p_nohit = evsi_binary_signal(p, lossA, lossB, lik_hit, lik_nohit)
    @test p_hit == 9//50        # 0.2*0.5 + 0.8*0.1 = 0.1+0.08 = 0.18
    @test p_nohit == 41//50
    @test post_hit == Rational{Int}[5//9, 4//9]      # P(rare|hit) = 0.1/0.18 = 5/9
    @test post_nohit == Rational{Int}[5//41, 36//41] # P(rare|nohit) = (0.2*0.5)/0.82 = 0.1/0.82 = 5/41

    # hit 観測後: rare が 5/9 に上がるので A の期待損失 50/9, B は 14/9 -> B を選ぶ。
    @test expected_loss(post_hit, lossA) == 50//9
    @test expected_loss(post_hit, lossB) == 14//9
    @test bayes_action_loss(post_hit, lossA, lossB) == 14//9
    # no-hit 後: rare が 5/41 に下がるので A は 50/41, B は 46/41 -> B まだ僅差で B。
    @test expected_loss(post_nohit, lossA) == 50//41
    @test expected_loss(post_nohit, lossB) == 46//41
    @test bayes_action_loss(post_nohit, lossA, lossB) == 46//41

    loss_with_signal = p_hit * (14//9) + p_nohit * (46//41)
    @test loss_with_signal == 6//5 - v_evsi
    @test v_evsi == 6//5 - loss_with_signal
    # この信号では no-hit でも行動が B のまま (境界的) なので EVSI は hit 時の切替価値だけ。
    # hit: B(14/9) は prior-B(6/5) より悪い局面に見えるが、信号込みの期待で評価する。
    @test v_evsi >= 0
    @test v_evsi <= evpi(p, lossA, lossB)              # EVSI <= EVPI (情報は完全情報を超えない)

    # 3) より情報的な信号 (rare なら必ず hit, inactive ならほぼ no-hit) は EVSI を押し上げる。
    lik_hit_strong = Rational{Int}[1//1, 1//20]
    lik_nohit_strong = Rational{Int}[0//1, 19//20]
    v_strong, post_hit_s, post_nohit_s, p_hit_s, _ = evsi_binary_signal(p, lossA, lossB, lik_hit_strong, lik_nohit_strong)
    @test p_hit_s == 6//25     # 0.2*1 + 0.8*0.05 = 0.24
    @test post_hit_s == Rational{Int}[5//6, 1//6]    # hit ならほぼ rare
    @test post_nohit_s == Rational{Int}[0//1, 1//1]  # no-hit なら inactive 確定
    # 強信号 hit 後: A = 5/6*10 = 25/3, B = 5/6*2 + 1/6*1 = 11/6 -> B
    @test expected_loss(post_hit_s, lossA) == 25//3
    @test expected_loss(post_hit_s, lossB) == 11//6
    @test bayes_action_loss(post_hit_s, lossA, lossB) == 11//6
    # no-hit 後は inactive 確定なので A(0) を選べる。
    @test bayes_action_loss(post_nohit_s, lossA, lossB) == 0//1
    @test v_strong >= v_evsi
    @test v_strong <= evpi(p, lossA, lossB)
    @test v_strong == 19//25   # 1.2 - (0.24*11/6 + 0.76*0) = 1.2 - 0.44 = 0.76
end
