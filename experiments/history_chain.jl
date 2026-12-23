# β* の履歴チェーンへの拡張 (Issue #3, ガラス球パストレーサ)
#
# 段階的に開口が変わる (0.08 → 0.12 → 0.16 → 0.20)。各段で
#   est_t = (1-β)·K_t + β·ḡ_t·est_{t-1}
# と更新するとき、理論最適は β*_t = V_t / (V_t + ḡ_t² W_{t-1})
# (W_{t-1} = 補正後履歴の分散)。実測の argmin と比較する。
#
#   julia --project=. experiments/history_chain.jl

using ComputationalFinanceCG
using Random
using Statistics
using LinearAlgebra
using Printf
using Test

function main(seed)
    holes = 0.08:0.02:0.24
    nh = length(holes)
    L = 15
    npilot = 20_000
    n = 2_000
    rng = Xoshiro(seed)
    scenes = [GlassScene(; hole_radius = r) for r in holes]

    mu = zeros(nh)
    mu_l = zeros(nh, L + 1)
    for (i, sc) in enumerate(scenes)
        s = 0.0
        for _ in 1:npilot
            vals = glass_path_values(sc, rng, :hole, 0.0, L)
            s += sum(vals)
            mu_l[i, :] .+= vals
        end
        mu[i] = s / npilot
    end
    mu_l ./= npilot
    # レベル別ゲイン比のばらつき (容量-精度の判断材料)
    gb = [mu_l[4, bb + 1] / mu_l[3, bb + 1] for bb in 0:10]
    @printf("  レベル別ゲイン g_b (段 3): %s\n  変動係数 = %.3f\n",
            string(round.(gb; digits = 3)), std(gb) / mean(gb))

    est = zeros(n)
    @printf("%4s %8s %10s %12s %11s %11s %10s\n", "段", "ḡ", "理論 β*",
            "実測 argmin", "MSE(β*)", "MSE(0)", "1/ḡ²")
    for i in 1:(nh - 1)
        g = mu[i + 1] / mu[i]
        H = zeros(n)
        K = zeros(n)
        SpA = zeros(n)
        sp_scene = GlassScene(scenes[i + 1].albedo, scenes[i + 1].env, (0.2, 0.0, 0.9),
                              (0.0, 0.0, -1.0), scenes[i + 1].center,
                              scenes[i + 1].radius, scenes[i + 1].ior,
                              scenes[i + 1].hole_radius)
        for r in 1:n
            k1 = sum(glass_path_values(scenes[i + 1], rng, :hole, 0.0, L))
            k2 = sum(glass_path_values(scenes[i + 1], rng, :hole, 0.0, L))
            K[r] = (k1 + k2) / 2
            H[r] = est[r] * g
            SpA[r] = sum(glass_path_values(sp_scene, rng, :hole, 0.0, L))
        end
        target = mu[i + 1]
        if i == 1
            mse0 = mean((K .- target) .^ 2)
            @printf("%4d %8.3f %10s %12s %11s %11.3e\n", i, g, "-", "-", "-", mse0)
            est .= K
            continue
        end
        VK = var(K)
        VH = var(H)
        bstar = VK / (VK + VH)
        best = (Inf, NaN)
        for beta in 0.0:0.05:0.95
            m = mean(((1 - beta) .* K .+ beta .* H .- target) .^ 2)
            m < best[1] && (best = (m, beta))
        end
        mse_bs = mean(((1 - bstar) .* K .+ bstar .* H .- target) .^ 2)
        mse0 = mean((K .- target) .^ 2)
        @printf("%4d %8.3f %10.3f %12.2f %11.3e %11.3e %10.2f\n", i, g, bstar,
                best[2], mse_bs, mse0, 1 / g^2)

        # 近傍 BLUE (K, H, 空間近傍) との比較
        X = hcat(K, H, SpA)
        iS = pinv(cov(X))
        w = iS * ones(3) / (transpose(ones(3)) * iS * ones(3))
        mse_blue = mean(((X * w) .- target) .^ 2)
        @printf("     BLUE (K,H,Sp): MSE = %.3e, w = %s\n", mse_blue,
                string(round.(w; digits = 3)))
        i == 3 && compare_beta(H, K, target)
        est .= (1 - bstar) .* K .+ bstar .* H
    end
end

# 短履歴の交差モーメントから β を推定し、理論 β* と MSE を比較する
function compare_beta(H, K, target)
    n = length(H)
    VH = var(H)
    VK = var(K)
    bstar = VK / (VK + VH)
    mse_fixed = mean((0.5 .* K .+ 0.5 .* H .- target) .^ 2)
    mse_bs = mean(((1 - bstar) .* K .+ bstar .* H .- target) .^ 2)
    @printf("\n  β* = %.3f: MSE = %.3e、固定 0.5: MSE = %.3e\n", bstar, mse_bs,
            mse_fixed)
    Tstar = recommended_window(K; c = 300.0, tmax = n ÷ 2)
    @printf("  (有効試行数モデル: T* = %d)\n", Tstar)
    for T in (100, 1000, Tstar)
        m = 0.0
        mmom = 0.0
        mhill = 0.0
        mdeb = 0.0
        mneff = 0.0
        mjs = 0.0
        seb_acc = 0.0
        mc0 = 0.0
        mcomb = 0.0
        mtrk = 0.0
        mclip = 0.0
        md = 0.0
        md2 = 0.0
        corr_acc = 0.0
        cnt = 0
        mt = MomentTracker(T)
        mtd = MomentTracker(T)
        for q in 1:(T - 1)
            push_sample!(mt, K[q], H[q])
            push_sample!(mtd, K[q], H[q])
        end
        for r in (T + 1):n
            Hw = @view H[(r - T):(r - 1)]
            Kw = @view K[(r - T):(r - 1)]
            mH = mean(Hw)
            mK = mean(Kw)
            vK = var(Kw)
            vH = var(Hw)
            c = cov(Kw, Hw)
            b = mH - mK
            den = vK + vH - 2c + b^2
            bh = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
            m += ((1 - bh) * K[r] + bh * H[r] - target)^2

            # MoM 版 (共分散は Var(K+H) - Var(K) - Var(H) の恒等式)
            vKm = mom_variance(Vector(Kw))[1]
            vHm = mom_variance(Vector(Hw))[1]
            vKHm = mom_variance(Vector(Kw .+ Hw))[1]
            cm = (vKHm - vKm - vHm) / 2
            denm = vKm + vHm - 2cm + b^2
            bhm = denm > 1e-12 ? clamp((vKm - cm) / denm, 0.0, 1.0) : 0.5
            mmom += ((1 - bhm) * K[r] + bhm * H[r] - target)^2

            # Hill 版 (クリップ + 尾補正、共分散は同じ恒等式)
            vKh, _ = hill_moment(Vector(Kw); B = 3)
            vHh, _ = hill_moment(Vector(Hw); B = 3)
            vKHh, _ = hill_moment(Vector(Kw .+ Hw); B = 3)
            ch = (vKHh - vKh - vHh) / 2
            denh = vKh + vHh - 2ch + b^2
            bhh = denh > 1e-12 ? clamp((vKh - ch) / denh, 0.0, 1.0) : 0.5
            mhill += ((1 - bhh) * K[r] + bhh * H[r] - target)^2

            # バイアス補正版: Y' = Y - b̂ として単純式 VK/(VK+VY) で混合
            bh2 = (vK + vH) > 0 ? vK / (vK + vH) : 0.5
            mdeb += ((1 - bh2) * K[r] + bh2 * (H[r] - b) - target)^2

            # 有効試行数 (Kish) で β を縮小 (PR #7 の知見: 少数試行では推定を信じすぎない)
            neff = sum(Kw)^2 / max(sum(Kw .^ 2), 1e-30)
            bh3 = bh * neff / (neff + 10)
            mneff += ((1 - bh3) * K[r] + bh3 * H[r] - target)^2

            # 最適値 (β0 = 0.5) への縮小: se_β = β(1-β)√(2/neffK + 2/neffH)
            neffK = sum(Kw)^2 / max(sum(Kw .^ 2), 1e-30)
            neffH = sum(Hw)^2 / max(sum(Hw .^ 2), 1e-30)
            bjs = 0.5
            if neffK > 0 && neffH > 0
                seb = bh * (1 - bh) * sqrt(2 / neffK + 2 / neffH)
                d0 = bh - 0.5
                bjs = abs(d0) > 1e-12 ? 0.5 + d0 * max(0.0, 1 - (seb / d0)^2) : 0.5
            end
            mjs += ((1 - bjs) * K[r] + bjs * H[r] - target)^2
            seb_acc += (neffK > 0 && neffH > 0) ? bh * (1 - bh) * sqrt(2 / neffK + 2 / neffH) : 0.0

            # C = 0 とみなす場合との比較
            den0 = vK + vH + b^2
            bc0 = den0 > 1e-12 ? clamp(vK / den0, 0.0, 1.0) : 0.5
            mc0 += ((1 - bc0) * K[r] + bc0 * H[r] - target)^2
            corr_acc += (vK > 0 && vH > 0) ? c / sqrt(vK * vH) : 0.0

            # 併用: 窓の標本分散と時間方向 2 階差分の逆分散結合
            vd = 0.0
            cd = 0
            for j in 2:(T - 1)
                vd += (Kw[j + 1] - 2 * Kw[j] + Kw[j - 1])^2
                cd += 1
            end
            vd = cd > 0 ? vd / cd / 6 : vK
            vcomb = ((T - 1) * vK + (T - 2) * vd) / (2T - 3)
            den_c = vcomb + vH + b^2
            bc = den_c > 1e-12 ? clamp(vcomb / den_c, 0.0, 1.0) : 0.5
            mcomb += ((1 - bc) * K[r] + bc * H[r] - target)^2

            # 差分比推定: β* = E[K·D]/E[D²] (D = K - H)。D は軽い裾を持つ
            Dw = Kw .- Hw
            bd = clamp(sum(Kw .* Dw) / max(sum(Dw .^ 2), 1e-30), 0.0, 1.0)
            md += ((1 - bd) * K[r] + bd * H[r] - target)^2

            # モジュール API (MomentTracker + beta_diff) による同じ推定
            push_sample!(mtd, K[r - 1], H[r - 1])
            bd2 = beta_diff(mtd)
            md2 += ((1 - bd2) * K[r] + bd2 * H[r] - target)^2

            # O(1) 走行モーメント版 (通常版と同じ β になるはず)
            push_sample!(mt, K[r - 1], H[r - 1])
            (vKt, vHt, ct, bt) = moments(mt)
            dent = vKt + vHt - 2ct + bt^2
            btr = dent > 1e-12 ? clamp((vKt - ct) / dent, 0.0, 1.0) : 0.5
            mtrk += ((1 - btr) * K[r] + btr * H[r] - target)^2
            bclip = clamp(bh, 0.1, 0.9)
            mclip += ((1 - bclip) * K[r] + bclip * H[r] - target)^2
            cnt += 1
        end
        @printf("  T=%d: 通常 %.2e, MoM %.2e, Hill %.2e, バイアス補正 %.2e, 有効試行数 %.2e, 最適値へ縮小 %.2e, C=0 %.2e, 併用 %.2e, 走行和 %.2e, クリップ %.2e, 差分比 %.2e, 差分比(API) %.2e (平均相関 %.3f, se_β %.3f)\n",
                T, m / cnt, mmom / cnt, mhill / cnt, mdeb / cnt, mneff / cnt,
                mjs / cnt, mc0 / cnt, mcomb / cnt, mtrk / cnt, mclip / cnt, md / cnt,
                md2 / cnt, corr_acc / cnt, seb_acc / cnt)
    end
    shrinkage_b0(H, K, target)

    # マルチスケール縮小: T=10 の β̂ を T=1000 の推定へ縮小
    n = length(H)
    betaL = fill(0.5, n)
    for r in 1001:n
        Hw = @view H[(r - 1000):(r - 1)]
        Kw = @view K[(r - 1000):(r - 1)]
        vK = var(Kw)
        vH = var(Hw)
        c = cov(Kw, Hw)
        b = mean(Hw) - mean(Kw)
        den = vK + vH - 2c + b^2
        betaL[r] = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
    end
    n0 = 100
    m_plain10 = 0.0
    m_multi = 0.0
    cnt = 0
    mt10 = MomentTracker(10)
    for q in 990:999
        push_sample!(mt10, K[q], H[q])
    end
    for r in 1001:n
        push_sample!(mt10, K[r - 1], H[r - 1])
        b10 = beta_multiscale(mt10, betaL[r]; n0 = 0.0)
        bm = beta_multiscale(mt10, betaL[r]; n0 = Float64(n0))
        m_plain10 += ((1 - b10) * K[r] + b10 * H[r] - target)^2
        m_multi += ((1 - bm) * K[r] + bm * H[r] - target)^2
        cnt += 1
    end
    @printf("  API 経由 (T=10): 素 = %.3e, 縮小 (n0=%d) = %.3e\n", m_plain10 / cnt,
            n0, m_multi / cnt)

    # 相関した履歴 (現在のサンプルを含む窓) での推定器比較
    for mfrac in (2, 4)
        Hc = (H .* (mfrac - 1) .+ K) ./ mfrac
        VK = var(K)
        VHc = var(Hc)
        C = cov(K, Hc)
        den = VK + VHc - 2C
        bfull = den > 1e-12 ? clamp((VK - C) / den, 0.0, 1.0) : 0.5
        bmarg = clamp(VK / (VK + VHc), 0.0, 1.0)
        D = K .- Hc
        bdiff = clamp(sum(K .* D) / max(sum(D .^ 2), 1e-30), 0.0, 1.0)
        mseb(bb) = mean(((1 - bb) .* K .+ bb .* Hc .- target) .^ 2)
        @printf("  相関履歴 m=%d: 周辺 %.3f (%.2e), 完全式 %.3f (%.2e), 差分比 %.3f (%.2e)\n",
                mfrac, bmarg, mseb(bmarg), bfull, mseb(bfull), bdiff, mseb(bdiff))
        @test mseb(bdiff) <= mseb(bmarg) + 1e-9
    end
end

function shrinkage_b0(H, K, target; T = 100)
    n = length(H)
    rows = Tuple{Float64, Float64, Float64, Float64}[]
    for r in (T + 1):n
        Hw = @view H[(r - T):(r - 1)]
        Kw = @view K[(r - T):(r - 1)]
        mH = mean(Hw)
        mK = mean(Kw)
        vK = var(Kw)
        vH = var(Hw)
        c = cov(Kw, Hw)
        b = mH - mK
        den = vK + vH - 2c + b^2
        bh = den > 1e-12 ? clamp((vK - c) / den, 0.0, 1.0) : 0.5
        neffK = sum(Kw)^2 / max(sum(Kw .^ 2), 1e-30)
        neffH = sum(Hw)^2 / max(sum(Hw .^ 2), 1e-30)
        seb = (neffK > 0 && neffH > 0) ?
              bh * (1 - bh) * sqrt(2 / neffK + 2 / neffH) : 0.0
        push!(rows, (bh, seb, K[r], H[r]))
    end
    half = length(rows) ÷ 2
    b0_data = median([x[1] for x in rows[1:half]])
    for (name, b0) in (("固定 0.5", 0.5), ("データ駆動", b0_data))
        m = 0.0
        for (bh, seb, kr, hr) in rows[(half + 1):end]
            d0 = bh - b0
            bj = abs(d0) > 1e-12 ? b0 + d0 * max(0.0, 1 - (seb / d0)^2) : b0
            m += ((1 - bj) * kr + bj * hr - target)^2
        end
        println("  β0=", round(b0; digits = 3), " (", name, "): MSE=",
                m / (length(rows) - half))
    end
end

for seed in 1:3
    main(seed)
end
