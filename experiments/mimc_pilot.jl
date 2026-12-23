# 窓長指針 (T* = c/p̂) を MIMC のパイロット数へ適用
#
#   julia --project=. experiments/mimc_pilot.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    L1 = 10
    L2 = 3
    eps = 2e-2

    # 参照値
    rng = Xoshiro(7)
    nref = 200_000
    s = 0.0
    for _ in 1:nref
        s += plain_nee_sample(scene, rng, L1, L2)
    end
    ref = s / nref
    @printf("参照値 = %.4f\n\n", ref)

    # パイロット数の指針: (0,0) インデックスの非ゼロ割合から T* を決める
    rng2 = Xoshiro(4)
    probe = [mimc_delta(scene, rng2, 0, 0) for _ in 1:2000]
    tstar = recommended_window(probe; c = 300.0, tmax = 5000)
    @printf("指針によるパイロット数 = %d\n\n", tstar)

    @printf("%12s %10s %12s %12s\n", "pilot", "推定値", "誤差", "最終コスト")
    for pilot in (200, tstar)
        rng3 = Xoshiro(4)
        res = mimc_run((l1, l2) -> mimc_delta(scene, rng3, l1, l2), L1, L2;
                       eps = eps, pilot = pilot)
        @printf("%12d %10.4f %12.2e %12.3e\n", pilot, res.estimate,
                abs(res.estimate - ref), res.cost)
    end
end

main()
