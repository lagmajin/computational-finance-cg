# 同一標本から β を選ぶ楽観バイアス (Issue #5 の残項目)
#
# K, Y を n 標本から推定し、その同じ標本で β̂ を選ぶと MSE を楽観評価する。
# 独立 seed で真の MSE と比べ、楽観量が 1/n 程度で減衰するかを測る。
#
# 真の分布: K = μ + σK ε1, Y = μ + b + σY (ρ ε1 + sqrt(1-ρ²) ε2), ε ~ N(0,1)
#
#   julia --startup-file=no experiments/same_sample_bias.jl

using Printf
using Statistics
using Random

function beta_star(σK, σY, ρ, b)
    return clamp((σK^2 - ρ * σK * σY) / (σK^2 + σY^2 - 2ρ * σK * σY + b^2), 0.0, 1.0)
end

function true_mse(beta, σK, σY, ρ, b)
    # E[((1-β)K + βY - μ)^2]
    return ((1 - beta) * σK + beta * ρ * σY)^2 + beta^2 * (σY^2 * (1 - ρ^2) + b^2)
end

function sample_beta(K::Vector{Float64}, Y::Vector{Float64})
    n = length(K)
    mK = mean(K)
    mY = mean(Y)
    VK = var(K)
    VY = var(Y)
    C = cov(K, Y)
    bh = mY - mK
    return clamp((VK - C) / (VK + VY - 2C + bh^2), 0.0, 1.0), VK, VY, C, bh
end

function plug_mse(beta, VK, VY, C, bh)
    return (1 - beta)^2 * VK + beta^2 * (VY + bh^2) + 2 * (1 - beta) * beta * C
end

function run_case(n, ρ, b; M=2000, σK=1.0, σY=1.0, seed=2024)
    rng = MersenneTwister(seed)
    bs = beta_star(σK, σY, ρ, b)
    est = Float64[]
    plug = Float64[]
    tru = Float64[]
    for _ in 1:M
        ε1 = randn(rng, n)
        ε2 = randn(rng, n)
        K = σK .* ε1
        Y = b .+ σY .* (ρ .* ε1 .+ sqrt(1 - ρ^2) .* ε2)
        bh, VK, VY, C, bb = sample_beta(K, Y)
        push!(est, bh)
        push!(plug, plug_mse(bh, VK, VY, C, bb))
        push!(tru, true_mse(bh, σK, σY, ρ, b))
    end
    return (βstar=bs, βhat=mean(est), bias=mean(est) - bs, plug=mean(plug),
            true_at_hat=mean(tru), true_at_star=true_mse(bs, σK, σY, ρ, b),
            optimism=mean(tru) - mean(plug), inflation=mean(tru) / true_mse(bs, σK, σY, ρ, b) - 1,
            sd_hat=std(est))
end

function main()
    ns = [4, 16, 64, 256]
    @printf("| n | ρ | b | β* | E[β̂] | 偏り | plug-in MSE | 真の MSE(β̂) | 楽観量 | 真の MSE(β*) | 相対膨張 |\n")
    @printf("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    rows = Dict()
    for (ρ, b) in ((-0.5, 0.0), (0.0, 0.0), (0.7, 0.0), (0.7, 0.3))
        for n in ns
            r = run_case(n, ρ, b)
            rows[(n, ρ, b)] = r
            @printf("| %d | %.1f | %.1f | %.4f | %.4f | %+.4f | %.4f | %.4f | %.4f | %.4f | %+.1f%% |\n",
                    n, ρ, b, r.βstar, r.βhat, r.bias, r.plug, r.true_at_hat, r.optimism,
                    r.true_at_star, 100 * r.inflation)
        end
    end

    # 1) 独立・無偏なら β* = 1/2 で β̂ もほぼ不偏
    r = rows[(256, 0.0, 0.0)]
    @assert abs(r.βstar - 0.5) < 1e-12
    @assert abs(r.bias) < 0.02 r.bias

    # 2) 楽観量 (真の MSE - plug-in) は n が小さいと正で、n とともに減る
    for (ρ, b) in ((-0.5, 0.0), (0.0, 0.0), (0.7, 0.0), (0.7, 0.3))
        o = [rows[(n, ρ, b)].optimism for n in ns]
        @assert o[1] > 0 o
        @assert o[1] > o[end] o
        # 重みの推定は n が小さいと下に偏る (0 のクランプも含む)
        @assert rows[(4, ρ, b)].bias < 0
    end

    # 3) 相対膨張は 1/n 程度で減衰するか: n=4 と n=256 の比 (1/n なら 64)
    for (ρ, b) in ((-0.5, 0.0), (0.0, 0.0), (0.7, 0.0), (0.7, 0.3))
        ratio = rows[(4, ρ, b)].inflation / rows[(256, ρ, b)].inflation
        @printf("ρ=%.1f b=%.1f: 相対膨張の比 n=4/n=256 = %.1f (1/n なら 64)\n", ρ, b, ratio)
        @assert 8 < ratio < 400 ratio
    end

    # 4) 相対膨張は n とともに減る
    for (ρ, b) in ((-0.5, 0.0), (0.0, 0.0), (0.7, 0.0), (0.7, 0.3))
        infl = [rows[(n, ρ, b)].inflation for n in ns]
        @assert all(x -> x > 0, infl) infl
        @assert infl[1] > infl[end] infl
    end

    println("\nすべての検査に合格")
end

main()
