# Compare same-data and held-out bias checks, with equal total pilot rows.
# julia --project=. experiments/history_bias_holdout.jl
include("history_step_budget.jl")

function pick_model(fitdata, checkdata, gain; tolerance=0.25)
    target = mean(view(fitdata, :, 1))
    check_target = mean(view(checkdata, :, 1))
    models = map(0:5) do nt
        a = columns(fitdata, nt, gain)
        w = fit(a, target)
        risk = mean(abs2, a*w .- target)
        checkbias = mean(columns(checkdata, nt, gain)*w) - check_target
        (nt=nt, w=w, risk=risk, checkbias=checkbias)
    end
    push!(models, (nt=-1, w=[1.0], risk=mean(abs2, view(fitdata,:,1) .- target), checkbias=0.0))
    eligible = findall(m -> abs(m.checkbias) <= tolerance*abs(check_target), models)
    models[eligible[argmin([models[j].risk for j in eligible])]]
end

function trial(x, seed; n=100_000, nref=1_000_000)
    @assert iseven(n)
    base = GlassScene(; center=(0.2,0.3,0.2))
    pilot = paths(base, x, n, seed)
    test = paths(base, x, n, seed+1)
    rng = Xoshiro(seed+2)
    mu = mean(sample_at(base, x, rand(rng, UInt64)) for _ in 1:nref)
    fitdata = view(pilot, 1:div(n,2), :)
    checkdata = view(pilot, div(n,2)+1:n, :)
    for gain in (1.0,2.0), method in ("same", "held")
        m = method == "same" ? pick_model(pilot, pilot, gain) : pick_model(fitdata, checkdata, gain)
        y = m.nt == -1 ? view(test,:,1) : columns(test, m.nt, gain)*m.w
        @printf("x=%.1f seed=%d gain=%.1f method=%s nt=%d reference=%.9g bias=%.9g mse=%.9g\n", x, seed, gain, method, m.nt, mu, mean(y)-mu, mean(abs2,y .- mu))
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    for x in (0.4,0.6,0.8), seed in 9101:100:10001
        trial(x,seed)
    end
end
