# GPU トレーサの V を GPU 割当器に渡し、Julia 参照解で照合する
#
#   julia --project=. experiments/gpu_tracer_ref.jl
# (事前に kernels/cuda で box_tracer.exe を実行し box_V.txt を作る)

using Printf

function main()
    root = normpath(joinpath(@__DIR__, ".."))
    dir = joinpath(root, "kernels", "cuda")
    V = parse.(Float64, readlines(joinpath(dir, "box_V.txt")))
    n = length(V)
    C = Float64.(1:n)
    eps = 1e-3

    open(joinpath(dir, "alloc_in.txt"), "w") do io
        println(io, n, " ", eps)
        for i in 1:n
            println(io, V[i], " ", C[i])
        end
    end
    cd(dir) do
        run(`$(joinpath(root, "build", "mlmc_alloc.exe"))`)
    end
    lines = readlines(joinpath(dir, "alloc_out.txt"))
    M = parse.(Float64, lines[1:n])
    cost = parse(Float64, lines[end])

    S = sum(sqrt.(V .* C))
    Mref = max.(1.0, ceil.(2 / eps^2 .* sqrt.(V ./ C) .* S))
    costref = sum(Mref .* C)

    @printf("インデックス数 = %d, S = %.4f\n", n, S)
    @printf("M の最大差 = %.3e\n", maximum(abs.(M .- Mref)))
    @printf("コスト: GPU %.6e, 参照 %.6e (相対差 %.2e)\n", cost, costref,
            abs(cost - costref) / costref)
end

main()
