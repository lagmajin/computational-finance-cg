# Julia compute-timing counterpart to ports/d/bench_freeflight.d (D/LDC hotspot port).
# Same free-flight collision/IS kernel and N/reps; Julia MersenneTwister stream differs from D,
# so this is wall-clock compute timing only, NOT a path/stream comparison. Run:
#   julia --startup-file=no ports/bench_freeflight.jl
using Random, Printf

collision_score(rng; sigma=2.0, h=1.0, D=1.0) =
    (u = rand(rng); X = -log(u)/sigma; X < D ? h/sigma : 0.0)

function run_rep(rng, N, sigma, h, D)
    s = 0.0
    for _ in 1:N
        s += collision_score(rng; sigma=sigma, h=h, D=D)
    end
    return s
end

function main()
    sigma, h, D = 2.0, 1.0, 1.0
    N = 1_000_000
    REPS = 5
    rng = MersenneTwister(20261226)

    run_rep(rng, 100_000, sigma, h, D)   # warmup/JIT compile (smaller N, same kernel)

    best_ns = typemax(UInt64)
    sink = 0.0
    for rep in 1:REPS
        t0 = time_ns()
        s = run_rep(rng, N, sigma, h, D)
        t1 = time_ns()
        best_ns = min(best_ns, t1 - t0)
        sink += s
        @printf("Julia rep %d N=%d sum=%.1f time=%.1f ms\n", rep, N, s, (t1 - t0)/1e6)
    end
    @printf("Julia min %.1f ms over %d reps (compute-only after warmup; checksum=%.1f)\n",
            best_ns/1e6, REPS, sink)
    return nothing
end

main()
