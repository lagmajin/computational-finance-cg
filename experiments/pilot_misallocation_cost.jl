# julia --startup-file=no experiments/pilot_misallocation_cost.jl
# 二段パイロット Neyman 配分の誤配分コスト (small-n pilot の zero-variance 見落とし)。
# 目的は「パイロット分散推定が当たるか」ではなく、配分決定の損失を exact に測る。
using Test, Printf

alloc_var(wA, varA, wB, varB, nA, nB) = wA^2*varA/nA + wB^2*varB/nB

function neyman_alloc(wA, sigA, wB, sigB, R; floor_n=1)
    a = wA * sigA
    b = wB * sigB
    if a + b == 0
        nA = fld(R, 2)
    else
        nA = clamp(round(Int, R * a / (a + b)), floor_n, R - floor_n)
    end
    return (nA, R - nA)
end

@testset "Pilot misallocation cost for two-stage Neyman allocation" begin
    # 2 層: 真の分散は A=1, B=4 (sigma 1,2)。重み 1/2, 残り本数 R=16。
    wA = 1//2; wB = 1//2
    varA = 1//1; varB = 4//1
    sigmaA = 1//1; sigmaB = 2//1
    R = 16

    oracle = neyman_alloc(wA, sigmaA, wB, sigmaB, R)
    @test oracle == (5, 11)
    v_oracle = alloc_var(wA, varA, wB, varB, oracle[1], oracle[2])
    @test v_oracle == 31//220

    proportional = (8, 8)
    v_prop = alloc_var(wA, varA, wB, varB, proportional[1], proportional[2])
    @test v_prop == 5//32

    # k=2 パイロット (ddof=1 分散): {0,2} -> s2 in {0,2}, {8,14} -> s2 in {0,8}。
    # 各層で 0/2 値が確率 1/2 ずつ (4 ケース等確率)。
    cases = (
        (0, 0, 8, 8),    # 両方ゼロ分散に見える -> デフォルト均等
        (0, 2, 1, 15),   # A だけゼロに見える -> A を餓死させる (真は varA=1)
        (1, 0, 15, 1),   # B だけゼロに見える -> B を餓死させる (真は varB=4 で最悪)
        (1, 2, 5, 11),   # 両方見える -> oracle
    )
    risks = Rational[]
    for (sA, sB, nA, nB) in cases
        n = neyman_alloc(wA, sA, wB, sB, R)
        @test n == (nA, nB)
        push!(risks, alloc_var(wA, varA, wB, varB, nA, nB))
    end
    @test risks == (5//32, 19//60, 61//60, 31//220)
    EV = sum(risks) // 4
    @test EV == 8609//21120

    # oracle < proportional < EV(plugin pilot)。零分散の見落としが配分を反転させる。
    @test v_oracle < v_prop < EV
    @test EV / v_oracle > 2                      # 期待損失は oracle の 2.9 倍

    # 収縮 (sigma hat <- (1-lambda)*sigma_hat + lambda*pooled) で破局を防ぐ。
    function shrunk_risk(lambda)
        out = Rational[]
        for (sA, sB, _, _) in cases
            pooled = (sA + sB) // 2
            a = (1 - lambda) * sA + lambda * pooled
            b = (1 - lambda) * sB + lambda * pooled
            nA, nB = neyman_alloc(wA, a, wB, b, R)
            push!(out, alloc_var(wA, varA, wB, varB, nA, nB))
        end
        return sum(out) // 4
    end
    @test shrunk_risk(1//1) == v_prop              # 完全 shrink = 均等/比例
    @test shrunk_risk(1//2) < EV                   # 中間 shrink は plugin より良い
    @test shrunk_risk(1//2) > v_prop               # ただし均等にはまだ負ける (この toy)

    @printf("oracle=%.6f prop=%.6f plugin-EV=%.6f shrink0.5-EV=%.6f (plugin/oracle=%.2f)\n",
            Float64(v_oracle), Float64(v_prop), Float64(EV), Float64(shrunk_risk(1//2)),
            Float64(EV / v_oracle))
end
