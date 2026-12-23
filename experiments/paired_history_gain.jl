# Run with julia experiments/paired_history_gain.jl
# Two independent pixel pairs, before and after scaling source A by 1/2.
# B is a constant second emitter. All arithmetic is rational.
using Test
using Statistics
using Printf

function check_gain(signal, b)
    pair(i) = (signal[i] + signal[5-i]) // 2
    target = sum(signal) // 8 + b
    current(j) = pair(j)/2 + b
    naive(i,j) = ((pair(i)+b)/2 + current(j))/2
    corrected(i,j) = (pair(i)/2+b + current(j))/2
    avg(f) = sum(f(i,j) for i in 1:4, j in 1:4)/16
    mse(f) = avg((i,j) -> (f(i,j)-target)^2)
    @test avg(corrected) == target
    @test avg(naive)-target == -b//4
    @test mse(naive) == mse(corrected) + (b//4)^2
    # 履歴を破棄して現在のペアだけを使う比較: MSE は 2 倍になる (容量は不要)
    @test 2*mse(corrected) == mse((i,j) -> current(j))
    return mse(corrected)
end

@testset "Paired history under an emitter gain change" begin
    for b in (0,1)
        @test check_gain([1,1,0,0], b) == 0
        @test check_gain([0,1,1,0], b) == 1//32
    end
end

# 二灯モデル: 一括補正 (平均調光) は (h1-h2)(a1-a2)/2 だけ偏る。
# 同じ調光器 (a1 == a2) なら標本ごとに差が消える。
@testset "Bulk gain correction vs per-source correction" begin
    combos = ((1, 0), (0, 1))
    for (a1, a2) in ((1//2, 1//2), (1//2, 1), (1//4, 3//4))
        for (h1, h2) in combos
            exact = h1 * a1 + h2 * a2
            bulk = (h1 + h2) * (a1 + a2) / 2
            @test bulk - exact == -(h1 - h2) * (a1 - a2) / 2
            if a1 == a2
                @test bulk == exact
            end
        end
    end
end

# 光源が近い (= 平均応答が等しい) 場合でも h1-h2 はサンプルごとに残る。
# 2 サンプルの履歴 + 2 サンプルの現在、各サンプルは光源 1/2 から等確率。
# 二項分布を全列挙して MSE を厳密に比較する。
@testset "Per-sample h imbalance: bulk vs per-source vs discard" begin
    probs = (1//4, 1//2, 1//4) # #光源1 の件数 0:2 の確率
    for (a1, a2) in ((1//2, 1//2), (1//2, 1), (1//4, 3//4))
        target = (2 * a1 + 2 * a2) // 4
        mse = Dict(:bulk => 0//1, :comp => 0//1, :disc => 0//1, :naive => 0//1)
        mean = Dict(:bulk => 0//1, :comp => 0//1, :disc => 0//1, :naive => 0//1)
        for i in 0:2, j in 0:2
            p = probs[i+1] * probs[j+1]
            H = i * a1 + (2 - i) * a2
            K = j * a1 + (2 - j) * a2
            ests = (bulk = (2 * (a1 + a2) / 2 + K) / 4,
                    comp = (H + K) / 4,
                    disc = K / 2,
                    naive = (2 + K) / 4)
            for (k, v) in pairs(ests)
                mse[k] += p * (v - target)^2
                mean[k] += p * v
            end
        end
        @test mean[:bulk] == target
        @test mean[:comp] == target
        @test mean[:disc] == target
        @test mean[:naive] == 2//4 + (a1 + a2) / 4
        println("a1=", a1, " a2=", a2, "  MSE bulk=", mse[:bulk], " comp=",
                mse[:comp], " disc=", mse[:disc], " naive=", mse[:naive])
        if a1 == a2
            @test mse[:bulk] == 0 && mse[:comp] == 0 && mse[:disc] == 0
        end
    end
end

# 光源数 K への一般化。2 サンプル履歴 + 2 サンプル現在、各サンプルは
# K 灯のどれかから等確率。多項分布を全列挙して MSE を厳密に比較する。
@testset "Per-sample h imbalance with K emitters" begin
    for K in (2, 3, 4, 5), gains in (fill(1//2, K), [k // (K + 1) for k in 1:K])
        target = sum(gains) // K
        abar = sum(gains) / K
        mse = Dict(:bulk => 0//1, :comp => 0//1, :disc => 0//1)
        mean = Dict(:bulk => 0//1, :comp => 0//1, :disc => 0//1)
        for ic in Iterators.product(fill(0:2, K)...),
            jc in Iterators.product(fill(0:2, K)...)

            sum(ic) == 2 && sum(jc) == 2 || continue
            p = 2 // (prod(factorial, ic) * K^2) *
                2 // (prod(factorial, jc) * K^2)
            H = sum(ic[k] * gains[k] for k in 1:K)
            Kc = sum(jc[k] * gains[k] for k in 1:K)
            ests = (bulk = (2 * abar + Kc) / 4, comp = (H + Kc) / 4, disc = Kc / 2)
            for (name, v) in pairs(ests)
                mse[name] += p * (v - target)^2
                mean[name] += p * v
            end
        end
        @test mean[:bulk] == target
        @test mean[:comp] == target
        @test mean[:disc] == target
        if !all(==(gains[1]), gains)
            println("K=", K, "  容量 (保存する数): 一括 1 / 成分別 ", K - 1,
                    " / 破棄 0   MSE: 一括 ", mse[:bulk], " / 成分別 ", mse[:comp],
                    " / 破棄 ", mse[:disc])
        end
        if all(==(gains[1]), gains)
            @test mse[:bulk] == 0 && mse[:comp] == 0 && mse[:disc] == 0
        end
    end
end

# 可視性ゲート付きの履歴 (Issue #1 × #3):
# 4 サンプル (履歴 2 + 現在 2)、各サンプルは光源 1/2 から等確率、
# 確率 1/2 のゲートで可視、重み 2 で逆確率補正する。
@testset "Gated history under a gain change" begin
    for K in (2, 3, 4, 5), gset in (fill(1//2, K), [k // (K + 1) for k in 1:K])
        abar = sum(gset) / K
        target = abar
        mse = Dict(:bulk => 0//1, :comp => 0//1, :disc => 0//1)
        for ks in Iterators.product(fill(1:K, 4)...),
            vs in Iterators.product(fill(0:1, 4)...)

            p = 1 // K^4 * 1 // 16
            gains = [gset[ks[i]] for i in 1:4]
            w = [2 * vs[i] for i in 1:4]
            H_hat = w[1] + w[2]
            K_hat = w[3] * gains[3] + w[4] * gains[4]
            Hc = w[1] * gains[1] + w[2] * gains[2]
            ests = (bulk = (H_hat * abar + K_hat) / 4, comp = (Hc + K_hat) / 4,
                    disc = K_hat / 2)
            for (k, v) in pairs(ests)
                mse[k] += p * (v - target)^2
            end
        end
        println("K=", K, " a=", gset, "  MSE bulk=", mse[:bulk], " comp=",
                mse[:comp], " disc=", mse[:disc])
    end
end

# 時間平均履歴の途中で光源 A の調光が変わった場合 (Issue #3 のタイトル):
# 履歴 2 サンプルは異なる時刻に取られ、サンプル 1 は変化前、2 は変化後。
@testset "Time-averaged history with a mid-window gain change" begin
    cur = (1//2, 1)    # 現在のゲイン (A, B)
    old1 = (1//1, 1)   # サンプル 1 を取った時点
    old2 = (1//2, 1)   # サンプル 2 を取った時点
    ybar = sum(cur) / 2
    stored = Rational{Int}[]
    exact = Rational{Int}[]
    for k1 in 1:2, k2 in 1:2
        push!(stored, old1[k1] + old2[k2])
        push!(exact, cur[k1] + cur[k2])
    end
    # 平均ゲイン補正 (x̄ = stored/2 なので推定は定数 2ȳ になる)
    est_avg = [2 * ybar for _ in 1:4]
    mse_avg = mean([(est_avg[i] - exact[i])^2 for i in 1:4])
    # 最小二乗回帰補正 c = E[s·e]/E[s²]
    c = sum(stored .* exact) / sum(stored .^ 2)
    est_reg = c .* stored
    mse_reg = mean([(est_reg[i] - exact[i])^2 for i in 1:4])
    err_comp = mean([c * stored[i] - exact[i] for i in 1:4]) # 成分別は厳密 (誤差 0)
    println("時間平均履歴 (途中で調光変化): MSE 平均ゲイン = ", mse_avg,
            ", 回帰補正 = ", mse_reg, ", 成分別 = 0 (厳密)")
    @test mse_avg == 1//8
    @test mse_reg == 51//800
    @test mse_reg < mse_avg
end

# ゲインが推定値の場合: 現在 2 サンプルから â_k を推定 (観測なしは事前値 1)
@testset "推定したゲインでの履歴補正" begin
    for gains in ((1//2, 1, 3//2), (1//2, 1//2, 1//2), (1//4, 1, 2))
        mse_bulk = 0//1
        mse_comp = 0//1
        for nc in Iterators.product(0:2, 0:2, 0:2), mc in Iterators.product(0:2, 0:2, 0:2)
            sum(nc) == 2 || continue
            sum(mc) == 2 || continue
            p = (2 // (prod(factorial, nc) * 9)) * (2 // (prod(factorial, mc) * 9))
            ahat = [mc[k] > 0 ? gains[k] : 1//1 for k in 1:3]
            bulk = 2 * sum(ahat) / 3
            comp = sum(nc[k] * ahat[k] for k in 1:3)
            exact = sum(nc[k] * gains[k] for k in 1:3)
            mse_bulk += p * (bulk - exact)^2
            mse_comp += p * (comp - exact)^2
        end
        println("gains = ", gains, "  MSE: 一括 = ", mse_bulk, ", 成分別 = ", mse_comp)
        @test mse_bulk != mse_comp || mse_bulk == 0
    end
end

# 現在サンプル数を増やすと一括/成分別の優劣がどう変わるか
@testset "推定ゲイン: サンプル数による境界" begin
    gains = (1//2, 1, 3//2)
    for mcur in (2, 4, 8, 16)
        mse_bulk = 0//1
        mse_comp = 0//1
        for nc in Iterators.product(0:2, 0:2, 0:2),
            mc in Iterators.product(0:mcur, 0:mcur, 0:mcur)

            sum(nc) == 2 || continue
            sum(mc) == mcur || continue
            p = (2 / (prod(factorial, nc) * 9.0)) *
                (factorial(mcur) / (prod(factorial, mc) * 3.0^mcur))
            ahat = [mc[k] > 0 ? gains[k] : 1//1 for k in 1:3]
            bulk = 2 * sum(ahat) / 3
            comp = sum(nc[k] * ahat[k] for k in 1:3)
            exact = sum(nc[k] * gains[k] for k in 1:3)
            mse_bulk += p * (bulk - exact)^2
            mse_comp += p * (comp - exact)^2
        end
        println("現在サンプル数 = ", mcur, ": 一括 = ", mse_bulk, ", 成分別 = ", mse_comp,
                " → ", mse_comp < mse_bulk ? "成分別" : "一括", "が勝ち")
    end
end

# ゲインのばらつき σ と事前値の質による境界
@testset "ゲインのばらつきと事前値の質による境界" begin
    for prior in (1//1, 3//4)
        @printf("\n事前値 = %s:\n%8s %14s %14s %8s\n", prior, "σ", "一括", "成分別", "勝者")
        for sigma in (0//1, 1//10, 1//4, 1//2)
            gains = (1 - sigma, 1//1, 1 + sigma)
            mse_bulk = 0//1
            mse_comp = 0//1
            for nc in Iterators.product(0:2, 0:2, 0:2),
                mc in Iterators.product(0:2, 0:2, 0:2)

                sum(nc) == 2 || continue
                sum(mc) == 2 || continue
                p = (2 // (prod(factorial, nc) * 9)) * (2 // (prod(factorial, mc) * 9))
                ahat = [mc[k] > 0 ? gains[k] : prior for k in 1:3]
                bulk = 2 * sum(ahat) / 3
                comp = sum(nc[k] * ahat[k] for k in 1:3)
                exact = sum(nc[k] * gains[k] for k in 1:3)
                mse_bulk += p * (bulk - exact)^2
                mse_comp += p * (comp - exact)^2
            end
            @printf("%8s %14s %14s %8s\n", string(sigma), mse_bulk, mse_comp,
                    mse_comp < mse_bulk ? "成分別" : "一括")
        end
    end
end

# データ駆動の事前値: 未観測光源には観測済みゲインの平均を使う
@testset "データ駆動の事前値" begin
    for sigma in (0//1, 1//4, 1//2)
        gains = (1 - sigma, 1//1, 1 + sigma)
        mse_bulk = 0//1
        mse_p1 = 0//1
        mse_pd = 0//1
        for nc in Iterators.product(0:2, 0:2, 0:2), mc in Iterators.product(0:2, 0:2, 0:2)
            sum(nc) == 2 || continue
            sum(mc) == 2 || continue
            p = (2 // (prod(factorial, nc) * 9)) * (2 // (prod(factorial, mc) * 9))
            obs = [k for k in 1:3 if mc[k] > 0]
            pr_d = isempty(obs) ? 1//1 : sum(gains[k] for k in obs) / length(obs)
            ahat1 = [mc[k] > 0 ? gains[k] : 1//1 for k in 1:3]
            ahatd = [mc[k] > 0 ? gains[k] : pr_d for k in 1:3]
            exact = sum(nc[k] * gains[k] for k in 1:3)
            mse_bulk += p * (2 * sum(ahat1) / 3 - exact)^2
            mse_p1 += p * (sum(nc[k] * ahat1[k] for k in 1:3) - exact)^2
            mse_pd += p * (sum(nc[k] * ahatd[k] for k in 1:3) - exact)^2
        end
        @printf("σ=%s: 一括 %s, 成分別(事前1) %s, 成分別(データ駆動) %s\n",
                string(sigma), mse_bulk, mse_p1, mse_pd)
    end
end

# 真の平均が事前値と異なる場合の階層事前値の再評価
@testset "階層事前値の再評価" begin
    for center in (1//1, 2//1), sigma in (1//4, 1//2)
        gains = (center - sigma, center, center + sigma)
        mse_bulk = 0//1
        mse_p1 = 0//1
        mse_pd = 0//1
        for nc in Iterators.product(0:2, 0:2, 0:2), mc in Iterators.product(0:2, 0:2, 0:2)
            sum(nc) == 2 || continue
            sum(mc) == 2 || continue
            p = (2 // (prod(factorial, nc) * 9)) * (2 // (prod(factorial, mc) * 9))
            obs = [k for k in 1:3 if mc[k] > 0]
            pr_d = isempty(obs) ? 1//1 : sum(gains[k] for k in obs) / length(obs)
            ahat1 = [mc[k] > 0 ? gains[k] : 1//1 for k in 1:3]
            ahatd = [mc[k] > 0 ? gains[k] : pr_d for k in 1:3]
            exact = sum(nc[k] * gains[k] for k in 1:3)
            mse_bulk += p * (2 * sum(ahat1) / 3 - exact)^2
            mse_p1 += p * (sum(nc[k] * ahat1[k] for k in 1:3) - exact)^2
            mse_pd += p * (sum(nc[k] * ahatd[k] for k in 1:3) - exact)^2
        end
        @printf("center=%s σ=%s: 一括 %s, 成分別(事前1) %s, 成分別(データ駆動) %s\n",
                string(center), string(sigma), mse_bulk, mse_p1, mse_pd)
    end
end

# 事前値のベイズ的重み付け: pr = (n0·1 + n_obs·平均観測) / (n0 + n_obs)
@testset "事前値のベイズ的重み付け" begin
    sigma = 1//2
    for center in (1//1, 2//1)
        gains = (center - sigma, center, center + sigma)
        @printf("\ncenter=%s:\n%8s %14s\n", center, "n0", "MSE(成分別)")
        for n0 in (0//1, 1//1, 2//1, 4//1, 100//1)
            mse = 0//1
            for nc in Iterators.product(0:2, 0:2, 0:2),
                mc in Iterators.product(0:2, 0:2, 0:2)

                sum(nc) == 2 || continue
                sum(mc) == 2 || continue
                p = (2 // (prod(factorial, nc) * 9)) * (2 // (prod(factorial, mc) * 9))
                obs = [k for k in 1:3 if mc[k] > 0]
                nobs = sum(mc)
                mobs = isempty(obs) ? 1//1 : sum(gains[k] for k in obs) / length(obs)
                pr = (n0 * 1 + nobs * mobs) / (n0 + nobs)
                ahat = [mc[k] > 0 ? gains[k] : pr for k in 1:3]
                exact = sum(nc[k] * gains[k] for k in 1:3)
                mse += p * (sum(nc[k] * ahat[k] for k in 1:3) - exact)^2
            end
            @printf("%8s %14s\n", string(n0), mse)
        end
    end
end

# 相関した光源ゲイン: a_k = 1 + (ρ·w + q·e_k)/4, w は共通ショック, e_k は個別
@testset "相関した光源ゲイン" begin
    for (rho, qq) in ((0//1, 1//1), (7//25, 24//25), (3//5, 4//5), (4//5, 3//5),
                      (1//1, 0//1))
        mse_bulk = 0//1
        mse_comp = 0//1
        for w in (-1//1, 1//1),
            es in Iterators.product(ntuple(_ -> (-1//1, 1//1), 3)...),
            nc in Iterators.product(0:2, 0:2, 0:2), mc in Iterators.product(0:2, 0:2, 0:2)

            sum(nc) == 2 || continue
            sum(mc) == 2 || continue
            gains = [1 + (rho * w + qq * es[k]) / 4 for k in 1:3]
            p = (1 // 2) * (1 // 8) * (2 // (prod(factorial, nc) * 9)) *
                (2 // (prod(factorial, mc) * 9))
            ahat = [mc[k] > 0 ? gains[k] : 1//1 for k in 1:3]
            bulk = 2 * sum(ahat) / 3
            comp = sum(nc[k] * ahat[k] for k in 1:3)
            exact = sum(nc[k] * gains[k] for k in 1:3)
            mse_bulk += p * (bulk - exact)^2
            mse_comp += p * (comp - exact)^2
        end
        println("ρ = ", rho, ": 一括 = ", mse_bulk, ", 成分別 = ", mse_comp, " → ",
                mse_comp < mse_bulk ? "成分別" : "一括", "が勝ち")
    end
end

# 現在サンプル数 m_cur による相関ゲイン境界の移動
@testset "相関ゲイン: m_cur による境界の移動" begin
    for mcur in (2, 4, 8)
        for (rho, qq) in ((3//5, 4//5), (1//1, 0//1))
            mse_bulk = 0.0
            mse_comp = 0.0
            for w in (-1//1, 1//1),
                es in Iterators.product(ntuple(_ -> (-1//1, 1//1), 3)...),
                nc in Iterators.product(0:2, 0:2, 0:2),
                mc in Iterators.product(0:mcur, 0:mcur, 0:mcur)

                sum(nc) == 2 || continue
                sum(mc) == mcur || continue
                gains = [1 + (rho * w + qq * es[k]) / 4 for k in 1:3]
                p = 0.5 * 0.125 * (2.0 / (prod(factorial, nc) * 9)) *
                    (factorial(mcur) / (prod(factorial, mc) * 3.0^mcur))
                ahat = [mc[k] > 0 ? gains[k] : 1//1 for k in 1:3]
                bulk = 2 * sum(ahat) / 3
                comp = sum(nc[k] * ahat[k] for k in 1:3)
                exact = sum(nc[k] * gains[k] for k in 1:3)
                mse_bulk += p * (bulk - exact)^2
                mse_comp += p * (comp - exact)^2
            end
            @printf("m_cur=%d ρ=%s: 一括 %.5f, 成分別 %.5f → %s\n", mcur, rho, mse_bulk,
                    mse_comp, mse_comp < mse_bulk ? "成分別" : "一括")
        end
    end
end
