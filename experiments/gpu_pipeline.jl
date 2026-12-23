# GPU MLMC パイプライン (分散 → 割当 → コスト) と Julia 参照解の照合
#
#   julia --project=. experiments/gpu_pipeline.jl

using Printf
using Statistics
using Random

function main()
    n = 64
    T = 128
    rng = Xoshiro(5)
    K = zeros(Float64, n, T)
    for i in 1:n
        for j in 1:T
            # スパイク状: 90% ゼロ + たまに大きい値
            K[i, j] = rand(rng) < 0.9 ? 0.0 : 2.0 * rand(rng)
        end
    end
    open("pipe_in.txt", "w") do io
        println(io, n, " ", T)
        for i in 1:n, j in 1:T
            println(io, K[i, j])
        end
    end
    run(`$(joinpath(pwd(), "build", "mlmc_pipeline.exe"))`)

    lines = readlines("pipe_out.txt")
    Vg = parse.(Float64, lines[1:n])
    Mg = parse.(Float64, lines[(n + 1):(2n)])
    costg = parse(Float64, lines[end])

    eps = 2e-2
    Vref = [var(K[i, :]) for i in 1:n]
    C = Float64.(1:n)
    S = sum(sqrt.(Vref .* C))
    Mref = max.(1.0, ceil.(2 / eps^2 .* sqrt.(Vref ./ C) .* S))
    costref = sum(Mref .* C)

    @printf("V の最大相対誤差 = %.2e\n", maximum(abs.(Vg .- Vref) ./ Vref))
    @printf("M の最大差 = %.3e\n", maximum(abs.(Mg .- Mref)))
    @printf("コスト: GPU %.6e, 参照 %.6e (相対差 %.2e)\n", costg, costref,
            abs(costg - costref) / costref)
end

main()
