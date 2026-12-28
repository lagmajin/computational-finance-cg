# julia --startup-file=no experiments/rr_multiseed_summary.jl
# rr_efficiency_multiseed.jl が rr_multiseed_results.txt に flush 保存した複数 seed の
# BoxScene RR 効率（naive / q=:albedo / q=0.5 / q=0.25）を読み、seed を越える頑健要約を出す。
# findings §3/§6 の「単発の heavy-tail 効率比は seed 間で大きく揺れ、正規 CI ではなく複数 seed・
# 中央値/範囲・ゼロヒット頻度で見る」へのローカル実データ応答。再実行可能な解析のみで新規
# トレーサ計算は行わない（生データはコミット済み rr_multiseed_results.txt）。
using Statistics, Printf

path = joinpath(@__DIR__, "..", "rr_multiseed_results.txt")
isfile(path) || error("results file not found: $path")

rows = NamedTuple[]
for line in eachline(path)
    m = match(r"seed=(\d+)\s+(naive|q=\S+)\s+mean=(\S+)\s+var=(\S+)\s+cost=(\S+)\s+eff=(\S+)", line)
    m === nothing && continue
    push!(rows, (
        seed = parse(Int, m.captures[1]),
        pol  = m.captures[2],
        mean = parse(Float64, m.captures[3]),
        var  = parse(Float64, m.captures[4]),
        cost = parse(Float64, m.captures[5]),
        eff  = parse(Float64, m.captures[6]),
    ))
end
isempty(rows) && error("no result rows parsed from $path")

pols = unique(r.pol for r in rows)
println("rr_multiseed robust summary — source: rr_multiseed_results.txt")
println("policies in file order: ", join(pols, ", "), " ; rows=", length(rows))
for pol in pols
    rs = filter(r -> r.pol == pol, rows)
    vars  = [r.var  for r in rs]
    effs  = [r.eff  for r in rs]
    means = [r.mean for r in rs]
    costs = [r.cost for r in rs]
    zerohit = count(r -> r.mean == 0.0 && r.var == 0.0, rs)
    inf_eff = count(isinf, effs)
    finite_eff = filter(isfinite, effs)
    eff_lo, eff_hi = isempty(finite_eff) ? (NaN, NaN) : (minimum(finite_eff), maximum(finite_eff))
    @printf("%-9s n=%d mean med=%.5f range[%.5f..%.5f] | var med=%.4g range %.3g..%.3g | eff med=%.3f finite-range %.3g..%.3g (Inf x%d) | cost med=%.3g | zero-hit=%d/%d\n",
        pol, length(rs), median(means), minimum(means), maximum(means),
        median(vars), minimum(vars), maximum(vars),
        median(effs), eff_lo, eff_hi, inf_eff,
        median(costs), zerohit, length(rs))
end
println("NOTE: q=0.25 の mean=0/var=0/eff=Inf は 200k で稀な長生存補償鎖が一度も接続しない")
println("      ゼロヒット/退化標本。Inf は 0/0 アーティファクトで真の無限効率ではない。")
println("      3 box-only 独立 seed のパイロット要約であり形式的 CI ではない; 大 N/マルチ seed・")
println("      防御的 IS/テールフロア・ガラス/caustic 他シーン・クラウド長時間/ログと Python は別。")
