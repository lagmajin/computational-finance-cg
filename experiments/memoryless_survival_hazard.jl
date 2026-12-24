# julia --startup-file=no experiments/memoryless_survival_hazard.jl
# 信用リスク/サバイバル解析のハザード率とメモリレス生存 (geometric/exponential)。
# 幾何生存 P(T>d)=q^d は memoryless: P(T>s+t | T>s)=q^t。
# ロシアンルーレット q^d 生存・幾何級数的な反射脱出 s^d・レジーム滞留 (1/p) の
# 「深さによらない一定ハザード」を与える。ギャンブラー破産 (±1 RW の到達確率) や
# RR マルチンゲール (重み平均の保存) とは別の、生存時間分布の性質。
using Test, Printf

surv(q, d) = q^d

@testset "Memoryless geometric survival and constant hazard" begin
    # 厳密有理数 q=1/2: 条件付き生存 q^(s+t)/q^s = q^t。
    q = 1//2
    s, t = 2, 3
    @test surv(q, s+t)/surv(q, s) == surv(q, t)
    @test surv(q, 5)/surv(q, 2) == 1//8
    # 1 ステップの打ち切りハザード 1-q=1/2、期待総ステップ 1/(1-q)=2、
    # 生存継続回数 (停止抽選までの成功数) q/(1-q)=1。どれも現在深さに依存しない。
    @test 1-q == 1//2
    @test 1/(1-q) == 2
    @test q/(1-q) == 1

    # 浮動小数点 q=0.9 (エネルギー RR / 反射生存に近い): q^10~0.3487, ハザード 0.1。
    qf = 0.9
    @test isapprox(surv(qf, 10), 0.3487; atol=5e-4)
    @test isapprox((1-qf), 0.1; atol=1e-12)
    @test isapprox(1/(1-qf), 10.0; atol=1e-12)
    # メモリレス: 10 段生き残った後の 10 段生存は最初から 10 段の生存と同じ。
    @test isapprox(surv(qf, 20)/surv(qf, 10), surv(qf, 10); atol=1e-12)
    # 連続指数ハザード lambda = -ln q で exp(-lambda d)=q^d。
    lambda = -log(qf)
    @test isapprox(exp(-lambda*10), surv(qf, 10); atol=1e-12)

    @printf("q=0.9: q^10=%.4f, hazard=%.2f, mean total depth=%.1f, memoryless q^20/q^10=q^10\n",
            surv(qf, 10), 1-qf, 1/(1-qf))
end
