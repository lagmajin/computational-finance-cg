# Training-mean bias gate on fitted allocation candidates.
# julia --project=. experiments/history_bias_gate.jl
include("history_step_budget.jl")

function trial(x, seed; n=100_000, nref=1_000_000, tolerance=0.25)
    base = GlassScene(; center=(0.2, 0.3, 0.2))
    train = paths(base, x, n, seed)
    test = paths(base, x, n, seed+1)
    rng = Xoshiro(seed+2)
    mu = mean(sample_at(base, x, rand(rng, UInt64)) for _ in 1:nref)
    target = mean(view(train, :, 1))
    for gain in (1.0, 2.0)
        models = map(0:5) do nt
            a = columns(train, nt, gain)
            w = fit(a, target)
            y = a*w
            (nt=nt, w=w, risk=mean(abs2, y .- target), bias=mean(y)-target)
        end
        # The current center sample is always eligible and uses no extra samples.
        push!(models, (nt=-1, w=[1.0], risk=mean(abs2, view(train,:,1) .- target), bias=0.0))
        normal = argmin([m.risk for m in models])
        eligible = findall(m -> abs(m.bias) <= tolerance*abs(target), models)
        gated = eligible[argmin([models[j].risk for j in eligible])]
        for (method, choice) in (("normal", normal), ("gated", gated))
            model = models[choice]
            y = model.nt == -1 ? view(test,:,1) : columns(test, model.nt, gain)*model.w
            @printf("x=%.1f seed=%d gain=%.1f method=%s nt=%d trainbias=%.9g target=%.9g reference=%.9g testbias=%.9g mse=%.9g\n", x, seed, gain, method, model.nt, model.bias, target, mu, mean(y)-mu, mean(abs2, y .- mu))
        end
    end
end
for x in (0.4, 0.6, 0.8), seed in 8101:100:9001
    trial(x, seed)
end
