# julia --startup-file=no experiments/compound_frequency_severity.jl
# 复合和 (frequency-severity / compound sum) の Wald 分散恒等式 exact core。
# 件数 N と 1 件あたり規模 X が独立で S=sum_{i=1}^N X_i (N=0 なら 0)。
#   E[S]   = E[N] E[X]
#   Var(S) = E[N] Var(X) + Var(N) E[X]^2
# 保険の集合請求 (frequency×severity)・MLMC のランダム件数パス寄与・Gamma-Poisson 件数と
# tail 規模 (tail_floor/CVaR) の合成に対応する。optional_stopping_wald.jl が停止時刻の平均
# E[S_tau]=mu E[tau] なら、こちらはランダム件数の平均・分散の分解 (件数変動 + 規模変動)。
using Test, Printf

compound_mean(EN, mux) = EN * mux
compound_var(EN, vx, varN, mux) = EN*vx + varN*mux^2

expected(vals, probs) = sum(probs[i]*vals[i] for i in eachindex(vals))
expected_sq(vals, probs) = sum(probs[i]*vals[i]^2 for i in eachindex(vals))

@testset "Compound sum: frequency-severity mean and Wald variance" begin
    # N∈{0,2} 各 1/2 (frequency), X∈{0,2} 各 1/2 (severity), 独立。
    # E[N]=1, Var(N)=1; E[X]=1, Var(X)=1。
    EN = 1
    varN = 1
    mux, vx = 1, 1

    @test compound_mean(EN, mux) == 1
    @test compound_var(EN, vx, varN, mux) == 2

    # 直接分布を全列挙: N=0 (1/2) と N=2 の X1,X2 組 (各 1/8) を畳み込み。
    # S=0: 1/2 + 1/8 = 5/8, S=2: 1/8+1/8=1/4, S=4: 1/8。
    svals = [0, 2, 4]
    sprobs = [5//8, 1//4, 1//8]
    @test sum(sprobs) == 1
    ES = expected(svals, sprobs)
    ES2 = expected_sq(svals, sprobs)
    @test ES == 1
    @test ES2 == 3
    @test ES2 - ES^2 == 2                       # 直接分散 = 公式 Var

    # 件数が決定的 (Var N=0) なら分散は E[N] Var(X) のみ (規模変動だけ)。
    # N=2 固定, X iid {0,2}: mean=2, Var=2*1=2。
    @test compound_mean(2, mux) == 2
    @test compound_var(2, vx, 0, mux) == 2

    # 件数変動 Var(N) は E[X]^2 を通じて総分散を増やす (frequency risk)。
    @test compound_var(EN, vx, varN, mux) > compound_var(EN, vx, 0, mux)

    # 保険/MLMC 解釈: 件数 N (Gamma-Poisson 等) と規模 X (tail/CVaR) の両方が変動すると、
    # 平均だけでなく件数の分散も総リスクに効く。

    @printf("Compound sum: E[N]=%s Var(N)=%s E[X]=%s Var(X)=%s -> E[S]=%s Var(S)=%s; direct pmf (5/8,1/4,1/8) moments match\n",
            string(EN), string(varN), string(mux), string(vx),
            string(compound_mean(EN,mux)), string(compound_var(EN,vx,varN,mux)))
end
