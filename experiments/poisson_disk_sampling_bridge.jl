# julia --startup-file=no experiments/poisson_disk_sampling_bridge.jl
# FE->CG 橋渡し (ブルーノイズ・サンプリング): Poisson disk (dart throwing) の最小距離保証と iid との対比。
#
# ランダム (iid) サンプルは近接ペアのクランプができ、規則格子は低周波エイリアスを作る。Poisson disk は
# 「どの 2 点も距離 r 以上」を満たすランダム点集合で、等方的なブルーノイズとしてピクセル/ディザ/光源
# サンプルパターンに使われる。ここでは dart throwing (候補を一様生成し、既存点に近ければ棄却) を
# 固定 seed で実装し、(1) 全ペア最小距離 ≥ r、(2) 決定論的再現、(3) 同数 iid には近接ペアが多い
# ことを独立検証する。閉形式ではなくアルゴリズム的コア (secretary/nim 等と同種)。
#
# 接続: Halton/Sobol (低差異列)・stratified/jittered (層化)・thin_lens/area_light (サンプル生成)・
#       アンチエイリアス/ディザ。FE の空間点過程・ハードコア過程 (hard-core point process) と同型。
using Test, Random, Printf

"Fixed-seed dart-throwing Poisson disk in [0,1]^2 with minimum pair distance r."
function poisson_disk(r; seed::Int=20270103, max_attempts::Int=40_000)
    rng = MersenneTwister(seed)
    pts = Tuple{Float64,Float64}[]
    r2 = r*r
    for _ in 1:max_attempts
        x = rand(rng); y = rand(rng)
        ok = true
        for (px, py) in pts
            dx = x - px; dy = y - py
            if dx*dx + dy*dy < r2
                ok = false
                break
            end
        end
        if ok
            push!(pts, (x, y))
        end
    end
    return pts
end

"Independent O(n^2) verification: global minimum pair distance and mean nearest-neighbor distance."
function pair_stats(pts)
    n = length(pts)
    nn = fill(Inf, n)
    gmin = Inf
    for i in 1:n
        xi, yi = pts[i]
        for j in (i+1):n
            xj, yj = pts[j]
            d = sqrt((xi-xj)^2 + (yi-yj)^2)
            gmin = min(gmin, d)
            nn[i] = min(nn[i], d)
            nn[j] = min(nn[j], d)
        end
    end
    return gmin, sum(nn)/n
end

iid_points(n; seed::Int=999) = begin
    rng = MersenneTwister(seed)
    [(rand(rng), rand(rng)) for _ in 1:n]
end

@testset "Poisson disk: min-distance invariant, determinism, blue-noise vs iid clumping" begin
    r = 0.07
    pts = poisson_disk(r)
    n = length(pts)

    # 領域内。
    @test all(0.0 <= x <= 1.0 && 0.0 <= y <= 1.0 for (x,y) in pts)
    # 十分な密度 (広い安全域)。
    @test 40 <= n <= 300

    gmin, mean_nn = pair_stats(pts)
    @test gmin >= r - 1e-12                 # 定義的保証: 全ペア距離 ≥ r
    @test mean_nn >= r - 1e-12              # 最近傍距離も全て ≥ r

    # 決定論的再現 (同 seed) と seed 依存。
    @test poisson_disk(r; seed=20270103) == pts
    @test poisson_disk(r; seed=424242) != pts

    # 同数の iid 一様点には r 未満の近接ペアが必ず出る (クランプ)。
    iid = iid_points(n)
    iid_min, iid_nn = pair_stats(iid)
    @test iid_min < r
    @test gmin > iid_min

    @printf("Poisson disk r=%.2f: n=%d, global min pair=%.4f (>=r), mean NN=%.4f; iid n=%d min pair=%.4f, mean NN=%.4f\n",
            r, n, gmin, mean_nn, n, iid_min, iid_nn)
end
