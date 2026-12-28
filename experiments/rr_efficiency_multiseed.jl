# julia --project=. --startup-file=no experiments/rr_efficiency_multiseed.jl
# BoxScene RR 効率順序の独立複数 seed レプリケーション (findings §3/§6 の「単発効率比は
# シード間で 5 倍超ブレ CI/反復が要る」へのローカル実トレーサ追試)。
#
# conditional_rr.jl / rr_optimal.jl は seed がハードコードで引数非対応のため、独立した
# box-only 反復ドライバを新規作成。各 seed で naive(delta_sample) と RR q=:albedo,0.5,0.25
# (delta_sample_rr) を conditional_rr.jl と同じループ・統計で回し、平均/分散/コスト/Var×Cost
# 効率比を rr_multiseed_results.txt に seed 完了ごとに flush 追記する (背景 kill/長時間でも
# 完了 seed の結果はファイルに残る)。
#
# 注意: conditional_rr.jl の Xoshiro(3) は glass CMC 400k 消費後に box へ入るため、この
# box-only 独立 seed 列 (101,202,303) とは RNG 状態が異なり数値は一致しない (独立反復)。
# 単発・重い裾の点推定を複数 seed で並べるパイロットであり、正式なマルチ seed CI ではない。
using ComputationalFinanceCG
using Random
using Printf

const N = 200_000
const L = 6
const SEEDS = (101, 202, 303)
const OUT = joinpath(@__DIR__, "..", "rr_multiseed_results.txt")

function emit(io, args...)
    println(stdout, args...)
    println(io, args...)
    flush(io)
    flush(stdout)
end

function run_seed(io, seed)
    rng = Xoshiro(seed)
    scene = BoxScene(albedo = 0.9, env = 1.0)

    m0, v0 = level_stats(() -> delta_sample(scene, rng, L), N)
    c0 = L + 1
    emit(io, "seed=", seed, " naive mean=", m0, " var=", v0, " cost=", c0, " eff=1.000")

    for q in (:albedo, 0.5, 0.25)
        s = 0.0; s2 = 0.0; c = 0.0
        for _ in 1:N
            v, used = delta_sample_rr(scene, rng, L; q = q)
            s += v
            s2 += v*v
            c += used
        end
        m = s/N
        v = (s2/N - m*m)*N/(N-1)
        cm = c/N
        eff = (v0*c0)/(v*cm)
        emit(io, "seed=", seed, " q=", q, " mean=", m, " var=", v, " cost=", cm, " eff=", eff)
    end
    emit(io, "SEED_DONE ", seed)
end

function main()
    open(OUT, "w") do io
        emit(io, "rr_multiseed BoxScene l=", L, " N=", N, " seeds=", SEEDS, " albedo=0.9 env=1.0")
        for seed in SEEDS
            run_seed(io, seed)
        end
        emit(io, "ALL_DONE")
    end
    println("WROTE ", OUT)
end

main()
