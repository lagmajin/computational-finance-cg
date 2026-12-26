# julia --startup-file=no experiments/branching_extinction_galton_watson.jl
# Galton-Watson 分岐過程の絶滅確率 exact core。
# 各個体が独立に X 個の子を残す。PGF f(s)=E[s^X]。絶滅確率 q は s=f(s) の [0,1] 最小解。
# 平均子数 m=E[X] が m<=1 (臨界以下) なら q=1 (確実に絶滅)、m>1 (超臨界) なら q<1 で正の生存確率。
# ここでは X∈{0,2}: P(X=0)=p0=a, P(X=2)=1-a の exact/Rational で閉じた根を持つ族を使う。
#   f(s)=a+(1-a)s^2,  m=2(1-a),  s=f(s) の根は s=1 と s=a/(1-a)。
#   したがって q = min(1, a/(1-a))。
# epidemic_sir_r0.jl (R0=1 の流行閾値) の確率的・系統版で、compound_frequency_severity.jl /
# poisson_thinning_superposition.jl (子数=頻度分布・PGF) や inverse_binomial/gamblers_ruin
# (到達・固定確率) とも接続する。
using Test, Printf

offspring_mean_binary(p0) = 2*(1-p0)
pgf_binary(s, p0) = p0 + (1-p0)*s^2
# この {0,2} 族の [0,1] 最小固定点。a<1/2 (m>1) で a/(1-a)<1、それ以外は q=1。
extinction_q_binary(p0) = min(1//1, p0/(1-p0))

@testset "Galton-Watson extinction: PGF smallest fixed point" begin
    # 超臨界: a=1/4 で子なし 1/4・2子 3/4、平均 m=3/2>1。
    p0 = 1//4
    @test offspring_mean_binary(p0) == 3//2

    f(s) = pgf_binary(s, p0)
    @test f(0) == p0          # f(0)=P(X=0)
    @test f(1) == 1           # PGF の正規化

    # s = 1/4 + (3/4)s^2 の固定点は s=1/3 と s=1。
    @test f(1//3) == 1//3
    @test f(1) == 1

    q = extinction_q_binary(p0)
    @test q == 1//3           # [0,1] の最小根
    @test 1 - q == 2//3       # 超臨界で正の長期生存確率

    # 臨界 a=1/2: m=1, (s-1)^2=0 の二重根、絶滅は確実 q=1。
    @test offspring_mean_binary(1//2) == 1
    @test extinction_q_binary(1//2) == 1

    # 亜臨界 a=3/4: m=1/2<1、q=1。
    @test offspring_mean_binary(3//4) == 1//2
    @test extinction_q_binary(3//4) == 1

    # 子なし確率 a が増えるほど絶滅しやすい (単調)。臨界以上では q=1 で飽和。
    @test extinction_q_binary(1//4) < extinction_q_binary(1//2)
    @test extinction_q_binary(1//2) == extinction_q_binary(3//4)

    @printf("Galton-Watson binary offspring: a=P(0)=%s, P(2)=%s, mean m=%s; q=min(1,a/(1-a))=%s (survival %s); critical a=1/2 and subcritical a=3/4 both q=1\n",
            string(p0), string(1-p0), string(offspring_mean_binary(p0)),
            string(q), string(1-q))
end
