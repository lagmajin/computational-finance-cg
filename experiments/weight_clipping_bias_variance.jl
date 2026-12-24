# julia --startup-file=no experiments/weight_clipping_bias_variance.jl
# IS 重みクリッピング (hard clipping) のバイアス-分散-MSE トレードオフ exact core。
# w = p/q, Z = w f, クリップ Z_c = min(w,c) f。c↓ で分散は下がるが
# E[Z_c] != mu となり系統誤差が入る。金融の重み制限/損失クリップと同じ構造で、
# 実レンダラの weight window / firefly clamp の「分散は減るがバイアスが入る」側。
using Test, Printf

function clip_stats(p, q, f, c)
    mu = sum(p[k]*f[k] for k in eachindex(p))
    W = [p[k]/q[k] for k in eachindex(p)]
    Zc = [min(W[k], c) * f[k] for k in eachindex(p)]
    mean = sum(q[k]*Zc[k] for k in eachindex(p))
    ez2 = sum(q[k]*Zc[k]^2 for k in eachindex(p))
    varc = ez2 - mean^2
    bias = mean - mu
    mse = varc + bias^2
    return (mu=mu, mean=mean, bias=bias, var=varc, mse=mse, W=W)
end

@testset "IS weight clipping bias-variance-MSE tradeoff" begin
    # 悪い提案: q が低寄与 outcome に 0.7 を置き、重要 outcome を過小サンプル。
    p = (1//4, 1//4, 1//4, 1//4)
    f = (1, 1, 1, 1)
    q = (1//10, 1//10, 1//10, 7//10)
    mu = 1

    unclipped = clip_stats(p, q, f, 5//2)
    @test unclipped.mu == mu
    @test unclipped.W == (5//2, 5//2, 5//2, 5//14)
    @test unclipped.mean == mu                 # 不偏
    @test unclipped.bias == 0
    @test unclipped.var == 27//28              # ~0.9643: 重い裾
    @test unclipped.mse == 27//28

    # c=1: 3 つの重い重み (2.5) を 1 に切る。分散は激減するが負のバイアス。
    c1 = clip_stats(p, q, f, 1//1)
    @test c1.mean == 11//20
    @test c1.bias == -9//20                    # -0.45
    @test c1.var == 243//2800                  # ~0.08679
    @test c1.mse == 81//280                    # ~0.2893
    @test c1.mse < unclipped.mse               # MSE は改善 (このレジーム)
    @test c1.var < unclipped.var
    @test abs(c1.bias) > abs(unclipped.bias)

    # c=5/14 (最小重みまでクリップ): 定数推定量になり分散 0 だがバイアス最大。
    cmin = clip_stats(p, q, f, 5//14)
    @test cmin.mean == 5//14
    @test cmin.bias == -9//14
    @test cmin.var == 0
    @test cmin.mse == 81//196                  # = bias^2

    # MSE 最適 (この区間の連続緩和) は c=1: 0.3c^2 - 0.6c + 33/56 の最小。
    # unclipped 比で MSE 3/10 まで低下、ただし不偏性は失う。
    @test c1.mse / unclipped.mse == 3//10
    @test c1.mse < cmin.mse
    @test c1.mse < clip_stats(p, q, f, 2//1).mse

    @printf("unclipped: bias=0 var=%.6f mse=%.6f; clip c=1: bias=%.3f var=%.6f mse=%.6f (%.0f%% of unclipped MSE)\n",
            Float64(unclipped.var), Float64(unclipped.mse),
            Float64(c1.bias), Float64(c1.var), Float64(c1.mse),
            100*Float64(c1.mse/unclipped.mse))
end
