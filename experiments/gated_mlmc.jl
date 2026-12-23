# ゲート付き対偶ペアを MLMC のレベル別サンプリングへ統合
#
# 各レベルの (V_l, C_l) を素朴とゲート付きで測り、コスト代理
# S² = (Σ_l √(V_l C_l))² を比較する。
#
#   julia --project=. experiments/gated_mlmc.jl

using ComputationalFinanceCG
using Random
using Statistics
using Printf

function main()
    scene = BoxScene(albedo = 0.9, env = 1.0)
    rng = Xoshiro(3)
    L = 20
    n = 10_000
    S_u = 0.0
    S_g = 0.0
    @printf("%4s %12s %12s %10s\n", "l", "V(素朴)", "V(ゲート)", "効率比")
    for l in 0:L
        s = 0.0
        s2 = 0.0
        c = 0.0
        for _ in 1:n
            v, used = delta_sample_rr(scene, rng, l; q = 1.0)
            s += v
            s2 += v * v
            c += used
        end
        m = s / n
        vu = max((s2 / n - m * m) * n / (n - 1), 0.0)
        cu = c / n

        s = 0.0
        s2 = 0.0
        c = 0.0
        for _ in 1:n
            v, used = delta_sample_gated(scene, rng, l)
            s += v
            s2 += v * v
            c += used
        end
        m = s / n
        vg = max((s2 / n - m * m) * n / (n - 1), 0.0)
        cg = c / n

        S_u += sqrt(vu * cu)
        S_g += sqrt(vg * cg)
        @printf("%4d %12.3e %12.3e %10.2f\n", l, vu, vg,
                iszero(vg * cg) ? Inf : (vu * cu) / (vg * cg))
    end
    @printf("MLMC コスト代理 (L=%d): 素朴 = %.3f, ゲート付き = %.3f, 比 = %.2f\n", L,
            S_u^2, S_g^2, S_g^2 / S_u^2)
end

main()
