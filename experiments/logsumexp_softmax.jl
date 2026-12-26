# julia --startup-file=no experiments/logsumexp_softmax.jl
# Log-sum-exp 数値安定化 + softmax 温度の exact/numeric core。
# entropic risk / Esscher tilt (entropic_risk_esscher_dro.jl) と IS 重み
# (p_i exp(theta L_i)/Z) は log 空間では log p + theta L の logsumexp。
#  naive な exp は theta L が大きいと overflow/Inf になるが、LSE は最大値シフトで安定。
using Test, Printf

function stable_lse(x)
    m = maximum(x)
    return m + log(sum(exp.(x .- m)))
end

function softmax(x, T)
    z = (x .- maximum(x)) ./ T
    e = exp.(z)
    return e ./ sum(e)
end

@testset "Log-sum-exp stability and softmax temperature" begin
    # 1) シフト不変性: 定数 c を足しても LSE は c 増えるだけ (安定版は overflow しない)。
    x = [0.0, 1.0, 2.0]
    l0 = stable_lse(x)
    l1 = stable_lse(x .+ 1000.0)
    @test isapprox(l1, l0 + 1000.0; atol=1e-8)

    # naive は overflow する領域でも安定 LSE は有限。
    big = [0.0, 1000.0]
    @test isinf(log(sum(exp.(big)))) == true   # naive: exp(1000)=Inf
    @test isfinite(stable_lse(big))
    @test isapprox(stable_lse(big), 1000.0 + log(1 + exp(-1000.0)); atol=1e-10)

    # 2) softmax は確率ベクトル。温度 T->0 で最大値に集中、T->∞ で一様。
    s = softmax([0.0, 1.0, 2.0], 1.0)
    @test all(s .> 0)
    @test isapprox(sum(s), 1.0; atol=1e-12)
    @test s[3] > s[2] > s[1]

    cold = softmax([0.0, 1.0, 2.0], 0.01)
    @test cold[3] > 0.99
    hot = softmax([0.0, 1.0, 2.0], 1000.0)
    @test all(isapprox.(hot, 1/3; atol=1e-3))

    # 3) Esscher / entropic との一致: log Z = LSE(log p + theta L), q=softmax(...)。
    p = [0.97, 0.02, 0.01]
    L = [0.0, 1.0, 10.0]
    theta = 0.5
    logits = log.(p) .+ theta .* L
    logZ = stable_lse(logits)
    q = softmax(logits, 1.0)
    Z = sum(p[i] * exp(theta * L[i]) for i in eachindex(p))
    @test isapprox(logZ, log(Z); atol=1e-10)
    @test isapprox(sum(q), 1.0; atol=1e-12)
    @test isapprox(q[3], 0.5967; atol=5e-3)  # entropic_risk_esscher_dro.jl の q* tail
    # entropic risk ER=(1/theta) log E exp(theta L) も安定版で。
    ER = logZ / theta
    @test isapprox(ER, 1.82224; atol=1e-3)

    @printf("LSE: naive overflows at 1000 but stable=%.4f; softmax cold max=%.3f hot~uniform; Esscher q tail=%.4f ER=%.4f\n",
            stable_lse(big), cold[3], q[3], ER)
end
