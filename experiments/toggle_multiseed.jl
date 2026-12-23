# 遮蔽切替ポリシーの複数シード再確認
#
#   julia --startup-file=no experiments/toggle_multiseed.jl

using Random
using Statistics
using Printf

function main()
    nfr = 2_000
    mutrue = 1.0
    policies = ("固定 0.9", "×0.5", "×0.7", "適応")
    nseed = 5
    mse = zeros(length(policies), nseed)
    ghost = zeros(length(policies), nseed)
    for seed in 1:nseed
        rng = Xoshiro(seed)
        vis = ones(nfr)
        for t in 2:nfr
            vis[t] = rand(rng) < 0.1 ? 1.0 - vis[t - 1] : vis[t - 1]
        end
        K = [vis[t] * (mutrue + randn(rng)) for t in 1:nfr]
        targets = vis .* mutrue
        for (pi, name) in enumerate(policies)
            e = zeros(nfr)
            e[1] = K[1]
            for t in 2:nfr
                toggle = (K[t] != 0) != (K[t - 1] != 0)
                beta = 0.9
                if toggle
                    if name == "×0.5"
                        beta = 0.45
                    elseif name == "×0.7"
                        beta = 0.63
                    elseif name == "適応"
                        lo = max(1, t - 50)
                        rate = count(j -> j > lo && ((K[j] != 0) != (K[j - 1] != 0)),
                                     lo:t) / (t - lo + 1)
                        beta = 0.9 * clamp(0.7 - 1.0 * rate, 0.3, 0.7)
                    end
                end
                e[t] = (1 - beta) * K[t] + beta * e[t - 1]
            end
            err = (e .- targets) .^ 2
            mse[pi, seed] = mean(err)
            ghost[pi, seed] = maximum(err)
        end
    end
    @printf("%10s %18s %18s\n", "ポリシー", "MSE (5 シード平均)", "最大誤差")
    for (pi, name) in enumerate(policies)
        @printf("%10s %10.4f ± %5.4f %10.4f ± %5.4f\n", name, mean(mse[pi, :]),
                std(mse[pi, :]) / sqrt(nseed), mean(ghost[pi, :]),
                std(ghost[pi, :]) / sqrt(nseed))
    end
end

main()
