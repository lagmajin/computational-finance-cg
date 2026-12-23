# GPU での MLMC 割当と Julia 参照解の相互検証
#
#   julia --project=. experiments/gpu_alloc.jl

using Printf

function main()
    n = 246
    eps = 2e-2
    V = [0.15 * 0.8^l1 * 0.25^l2 + 1e-8 for l1 in 0:40 for l2 in 0:5]
    C = [Float64((l1 + 1) * (1 << l2)) for l1 in 0:40 for l2 in 0:5]

    open("alloc_in.txt", "w") do io
        println(io, n, " ", eps)
        for i in 1:n
            println(io, V[i], " ", C[i])
        end
    end
    run(`$(joinpath(pwd(), "build", "mlmc_alloc.exe"))`)

    lines = readlines("alloc_out.txt")
    M = parse.(Float64, lines[1:n])
    cost = parse(Float64, lines[end])

    base = sum(sqrt.(V .* C))
    Mref = max.(1.0, ceil.(2 / eps^2 .* sqrt.(V ./ C) .* base))
    costref = sum(Mref .* C)

    @printf("最大 |M - Mref| = %.3e\n", maximum(abs.(M .- Mref)))
    @printf("コスト: GPU %.6e, 参照 %.6e (相対差 %.2e)\n", cost, costref,
            abs(cost - costref) / costref)
end

main()
