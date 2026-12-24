# Diagnose the held-out constraint for five previously selected models.
# julia --project=. experiments/history_bias_check_diagnostic.jl
include("history_bias_holdout.jl")

function diagnose(x,seed; n=100_000)
    base=GlassScene(;center=(0.2,0.3,0.2))
    pilot=paths(base,x,n,seed)
    fitdata=view(pilot,1:50_000,:)
    check=view(pilot,50_001:100_000,:)
    model=pick_model(fitdata,check,2.0)
    center=view(check,:,1)
    y=model.nt == -1 ? center : columns(check,model.nt,2.0)*model.w
    diff=mean(y)-mean(center)
    factor=diff >= 0 ? 1.25 : 0.75
    # The check prediction and its center target use matched rows.
    signed = diff >= 0 ? y .- factor.*center : factor.*center .- y
    margin=mean(signed)
    se=std(signed)/sqrt(length(signed))
    @assert margin <= 1e-12
    @printf("x=%.1f seed=%d nt=%d center=%.9g diff=%.9g margin=%.9g se=%.9g\n",x,seed,model.nt,mean(center),diff,margin,se)
end
for (x,seed) in ((0.6,9501),(0.6,9801),(0.8,9201),(0.8,9701),(0.8,10001))
    diagnose(x,seed)
end
