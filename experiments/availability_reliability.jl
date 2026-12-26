# julia --startup-file=no experiments/availability_reliability.jl
# 修理可能系の定常アベイラビリティと直列/並列冗長の exact core。
# 故障 MTTF, 修理 MTTR (指数/メモリレスを仮定) のとき A = MTTF/(MTTF+MTTR) = μ/(μ+λ)。
# 直列 (全必要): A_sys=prod A_i (弱い方に下がる)。並列冗長 (1 台で可): 1-prod(1-A_i) (上がる)。
# memoryless_survival_hazard.jl / M/M/1 (mm1_queue.jl) の指数・レートと、Erlang B 損失容量、
# GPU/レンダラ・パイロット処理サービスの稼働率・冗長構成に接続する信頼性/OR 古典。
using Test, Printf

availability_time(mttf, mttr) = mttf // (mttf + mttr)
availability_rates(fail_rate, repair_rate) = repair_rate // (repair_rate + fail_rate)
series_availability(As) = prod(As)
parallel_availability(As) = 1 - prod(1 - a for a in As)

@testset "Availability: MTTF/MTTR uptime, series vs parallel redundancy" begin
    # MTTF=100, MTTR=25 -> A=100/125=4/5。レート λ=1/100, μ=1/25 でも同じ。
    mttf, mttr = 100, 25
    A = availability_time(mttf, mttr)
    @test A == 4//5
    lam, mu = 1//100, 1//25
    @test availability_rates(lam, mu) == A

    # 直列 2 台: (4/5)^2=16/25 < 4/5 (全て必要だと弱い方以下に下がる)。
    As = [4//5, 4//5]
    @test series_availability(As) == 16//25
    @test series_availability(As) < A
    @test series_availability([1//2, 4//5]) <= min(1//2, 4//5)

    # 並列冗長 2 台 (1 台でも可): 1-(1/5)^2=24/25 > 4/5。
    @test parallel_availability(As) == 24//25
    @test parallel_availability(As) > A
    @test parallel_availability([1//2, 1//2]) == 3//4

    # MTTF 増 / MTTR 減で A は単調増加。
    @test availability_time(200, 25) > A
    @test availability_time(100, 10) > A

    # 直列は台数で単調減、並列は台数で単調増。
    @test series_availability([4//5,4//5,4//5]) < series_availability([4//5,4//5])
    @test parallel_availability([4//5,4//5,4//5]) > parallel_availability([4//5,4//5])

    @printf("Availability: MTTF=%s MTTR=%s A=%s; series x2=%s (<%s), parallel x2=%s (>%s); redundancy raises uptime\n",
            string(mttf), string(mttr), string(A),
            string(series_availability(As)), string(A),
            string(parallel_availability(As)), string(A))
end
