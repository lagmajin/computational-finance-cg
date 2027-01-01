# julia --startup-file=no experiments/conjugate_gradient_spd_bridge.jl
# 共役勾配法 (CG): SPD 線形系 A x = b の exact 有限ステップ収束 core。
# CG は勾配降下 (最急降下) が条件数で遅くなる問題を、A-共役方向 p_k で解く:
#   r_k = b-Ax_k, p0=r0, α_k=(r_k·r_k)/(p_k·A p_k), x_{k+1}=x_k+α_k p_k,
#   r_{k+1}=r_k-α_k A p_k, β_{k+1}=(r_{k+1}·r_{k+1})/(r_k·r_k), p_{k+1}=r_{k+1}+β_{k+1}p_k.
# SPD 行列・exact Rational なら n ステップ以内で厳密解 (丸め誤差なし)。対角二次の勾配降下
# (gradient_descent_conditioning_bridge.jl) が誤差縮小率 q=(κ-1)/(κ+1) で遅くなるのに対し、
# CG は Krylov 部分空間で最適化し、前処理と組むと大規模線形系/ガウス過程/レンダ線形化の主役。
#
# FE<->CG/ML 対応: ニューラル読み出し/ガウス過程の正規方程式・Poisson/radiosity 線形系・
# 逆問題/最適化の二次近似。実運用は Float/前処理付き CG だが、ここは exact 有限収束の骨格。
using Test

# Rational/Int で exact に扱うため、通常の行列ベクトル演算を明示的に書く。
matvec(A, x) = [sum(A[i, j] * x[j] for j in eachindex(x)) for i in 1:size(A, 1)]
dotv(x, y) = sum(x[i] * y[i] for i in eachindex(x))

function conjugate_gradient(A, b; maxiter::Int=length(b))
    x = zeros(Rational{Int}, length(b))
    r = copy(b)                  # r0 = b - A*x0 = b
    p = copy(r)
    rsold = dotv(r, r)
    steps = 0
    history = [(copy(x), copy(r), rsold)]
    for _ in 1:maxiter
        rsold == 0 && break
        Ap = matvec(A, p)
        denom = dotv(p, Ap)      # SPD なら > 0
        alpha = rsold // denom
        x = x .+ alpha .* p
        r = r .- alpha .* Ap
        rsnew = dotv(r, r)
        steps += 1
        push!(history, (copy(x), copy(r), rsnew))
        rsnew == 0 && break
        beta = rsnew // rsold
        p = r .+ beta .* p
        rsold = rsnew
    end
    return x, steps, history
end

@testset "Conjugate gradient: exact SPD solve, A-conjugacy, finite termination" begin
    # SPD 2x2: 固有値 2 と 4、条件数 2 (良条件)。
    A = Rational{Int}[4 1;
                      1 3]
    b = Rational{Int}[1, 2]
    x, steps, hist = conjugate_gradient(A, b)

    # 厳密解: [1/11, 7/11]。
    @test x == Rational{Int}[1//11, 7//11]
    @test matvec(A, x) == b
    @test steps == 2              # n=2 で 2 ステップ以内に厳密収束

    # 残差は最終的に 0。
    r0 = hist[1][2]
    rfinal = hist[end][2]
    @test r0 == b
    @test rfinal == Rational{Int}[0, 0]
    @test hist[end][3] == 0

    # 中間ステップでも勾配降下のように誤差が単調とは限らないが、残差ノルム^2 は減少。
    rs = [h[3] for h in hist]
    @test rs[1] > rs[2] > rs[3] || (rs[2] > rs[3] && rs[3] == 0)

    # 方向の A-共役性: p0=r0, p1=r1+β p0 が A-共役 (p0^T A p1 == 0)。
    p0 = copy(b)
    Ap0 = matvec(A, p0)
    alpha0 = dotv(b, b) // dotv(p0, Ap0)
    r1 = b .- alpha0 .* Ap0
    beta1 = dotv(r1, r1) // dotv(b, b)
    p1 = r1 .+ beta1 .* p0
    @test dotv(p0, matvec(A, p1)) == 0
    # 残差直交性 r1·r0 == 0 も成り立つ。
    @test dotv(r1, r0) == 0

    # 初期値が既に解なら 0 ステップ。
    b0 = Rational{Int}[0, 0]
    xz, stepsz, _ = conjugate_gradient(A, b0)
    @test xz == Rational{Int}[0, 0]
    @test stepsz == 0

    # 3x3 SPD (対角優位) でも exact 収束。
    A3 = Rational{Int}[4 1 0;
                       1 3 1;
                       0 1 2]
    b3 = Rational{Int}[1, 2, 3]
    x3, steps3, hist3 = conjugate_gradient(A3, b3)
    @test matvec(A3, x3) == b3
    @test steps3 <= 3
    @test hist3[end][2] == Rational{Int}[0, 0, 0]
    # 解の成分確認 (A3*x3==b3 で exact に保証済み): [2/9, 1/9, 13/9]。
    @test x3 == Rational{Int}[2//9, 1//9, 13//9]

    println("CG SPD: 2x2 steps=$(steps) x=$(x), residual^2=$(rs[1])->$(rs[2])->$(rs[3]);")
    println("  A-conjugacy p0^T A p1=0, r1·r0=0; 3x3 steps=$(steps3) x=$(x3) exact.")
end
