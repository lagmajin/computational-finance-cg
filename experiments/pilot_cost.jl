# パイロット費用の削減と再利用停止条件 (Issue #8)
#
# 独立パイロット (全インデックスを個別に) と結合パイロット
# (1 パスで全インデックス) の時間を実測する。
#
#   julia --project=. experiments/pilot_cost.jl

using ComputationalFinanceCG
using Random
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    @printf("%10s %12s %12s %8s\n", "(L1,L2)", "独立 [s]", "結合 [s]", "比")
    for (L1, L2) in ((20, 4), (40, 5))
        np = 200
        rng = Xoshiro(1)
        t0 = time_ns()
        for _ in 1:np
            for l1 in 0:L1, l2 in 0:L2
                mimc_delta(scene, rng, l1, l2)
            end
        end
        t_ind = (time_ns() - t0) / 1e9

        rng = Xoshiro(1)
        t0 = time_ns()
        for _ in 1:np
            mimc_path_values(scene, rng, L1, L2; lo = 0.10, hi = 0.50)
        end
        t_sh = (time_ns() - t0) / 1e9
        @printf("%10s %12.2f %12.2f %8.1f\n", string((L1, L2)), t_ind, t_sh,
                t_ind / t_sh)
    end

    # 再利用停止条件の精緻化:
    # R > 1 + o + pilot/(N_f · frame_cost)
    # o = 0.003 (インクリメンタル更新)、パイロットが最終実行の数割なら
    # N_f フレームで償却した閾値は N_f とともに 1 + o に近づく。
    o = 0.003
    @printf("\n再利用停止条件 R > 1 + o + pilot/(N_f·frame) (o = %.3f):\n", o)
    @printf("%8s %10s %12s\n", "N_f", "pilot/frame", "閾値 R")
    for (nf, pr) in ((1, 0.40), (10, 0.40), (100, 0.40), (1, 0.03))
        @printf("%8d %10.2f %12.3f\n", nf, pr, 1 + o + pr / nf)
    end
end

main()
