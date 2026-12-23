# Run with julia experiments/paired_history_gain.jl
# Two independent pixel pairs, before and after scaling source A by 1/2.
# B is a constant second emitter. All arithmetic is rational.
using Test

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
