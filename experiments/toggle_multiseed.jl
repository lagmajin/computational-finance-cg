# 遮蔽切替ポリシーの応答則の比較
#
# 固定 β、切替時の半減、イノベーションの大きさに応じた指数的応答
#   β = 0.9·exp(-λ|K - e_{t-1}|/σ)
# を 5 シードで比較する。
#
#   julia --startup-file=no experiments/toggle_multiseed.jl

using Random
using Statistics
using Printf

function main()
    nfr = 2_000
    mutrue = 1.0
    sigfun = (t, K) -> begin
        t > 2 || return 1.0
        s = var(@view K[max(1, t - 30):(t - 1)])
        return sqrt(isfinite(s) ? max(s, 1e-12) : 1e-12)
    end
    rules = [
        ("固定 0.9", (t, K, e) -> 0.9),
        ("×0.5", (t, K, e) -> ((K[t] != 0) != (K[t - 1] != 0)) ? 0.45 : 0.9),
        ("×0.7", (t, K, e) -> ((K[t] != 0) != (K[t - 1] != 0)) ? 0.63 : 0.9),
        ("exp λ=0.5", (t, K, e) -> 0.9 * exp(-0.5 * abs(K[t] - e[t - 1]) / sigfun(t, K))),
        ("exp λ=1", (t, K, e) -> 0.9 * exp(-1.0 * abs(K[t] - e[t - 1]) / sigfun(t, K))),
        ("exp λ=2", (t, K, e) -> 0.9 * exp(-2.0 * abs(K[t] - e[t - 1]) / sigfun(t, K))),
    ]
    nseed = 5
    mse = zeros(length(rules), nseed)
    ghost = zeros(length(rules), nseed)
    for seed in 1:nseed
        rng = Xoshiro(seed)
        vis = ones(nfr)
        for t in 2:nfr
            vis[t] = rand(rng) < 0.1 ? 1.0 - vis[t - 1] : vis[t - 1]
        end
        K = [vis[t] * (mutrue + randn(rng)) for t in 1:nfr]
        targets = vis .* mutrue
        for (ri, (_, rule)) in enumerate(rules)
            e = zeros(nfr)
            e[1] = K[1]
            for t in 2:nfr
                beta = rule(t, K, e)
                e[t] = (1 - beta) * K[t] + beta * e[t - 1]
            end
            err = (e .- targets) .^ 2
            mse[ri, seed] = mean(err)
            ghost[ri, seed] = maximum(err)
        end
    end
    @printf("%12s %18s %18s\n", "ポリシー", "MSE (5 シード平均)", "最大誤差")
    for (ri, (name, _)) in enumerate(rules)
        @printf("%12s %10.4f ± %5.4f %10.4f ± %5.4f\n", name, mean(mse[ri, :]),
                std(mse[ri, :]) / sqrt(nseed), mean(ghost[ri, :]),
                std(ghost[ri, :]) / sqrt(nseed))
    end
end

main()
