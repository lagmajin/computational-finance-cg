# 半球 NEE vs 開口狙い NEE の収束 (床点、解析値が既知)
#
# 床点 (0,0,-1) から開口 (半径 0.12, 高さ z=1) を見る NEE の値。
# 解析値 = ρ·E·rh²/(h² + rh²) (開口コーンは ω_z > 0.9 なので E = 10)。
# 床点では回転対称性により φ に依存しないので、層化数 l2 ごとに決定的。
#
#   julia --project=. experiments/nee_convergence.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    xf = (0.0, 0.0, -1.0)
    nf = (0.0, 0.0, 1.0)
    analytic = 0.9 * 10 * 0.12^2 / (2^2 + 0.12^2)
    @printf("解析値 = %.7f\n", analytic)
    @printf("%6s %16s %14s %14s\n", "l2", "半球 (開口可視)", "開口狙い(中点)", "開口狙い(層内一様)")
    rngj = Xoshiro(3)
    for l2 in (0, 2, 4, 8, 12, 14, 16)
        h = nee_env_glass(xf, nf, l2, 0.7, 0.9, 0.12)
        q = nee_env_hole(xf, nf, l2, 0.7, 0.9, 0.12)
        qr = sum(nee_env_hole(xf, nf, l2, 0.7, 0.9, 0.12, rand(rngj)) for _ in 1:1_000) / 1_000
        @printf("%6d %16.7f %14.7f %14.7f\n", l2, h, q, qr)
    end
end

main()
