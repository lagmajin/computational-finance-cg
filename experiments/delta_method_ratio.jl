# julia --startup-file=no experiments/delta_method_ratio.jl
# Delta method for ratio/nonlinear estimators: O(1/n) variance and second-order bias exact core.
# SNIS の比推定量バイアス (snis_ratio_bias.jl) と Jensen 凸性バイアス (jensen_convexity_bias.jl)
# の一般的な二次近似を、共分散行列からの閉形式で固定する。金融の比率指標・ヘッジ比・
# 単位コスト当たり効率の推定でも同じ形。Xbar,Ybar は iid 平均、g(x,y)=y/x。
using Test, Printf

# r=mu_y/mu_x, Sigma=[[sx2,sxy],[sxy,sy2]], n サンプル。
# Var(g(Xbar,Ybar)) ~ (1/(n mu_x^2)) [sy2 - 2 r sxy + r^2 sx2].
delta_var(r, mux, sx2, sxy, sy2, n) = (sy2 - 2*r*sxy + r^2*sx2) / (n * mux^2)
# E[g] - g(mu) ~ (1/(n mu_x^2)) (r sx2 - sxy)  (Hessian の trace から).
delta_bias(r, mux, sx2, sxy, n) = (r*sx2 - sxy) / (n * mux^2)

# 勾配 ∇g=(-r/mu_x, 1/mu_x) の二次形式でも Var を検算。
function delta_var_gradient(r, mux, sx2, sxy, sy2, n)
    gx, gy = (-r) // mux, 1 // mux
    Sig = [[sx2, sxy], [sxy, sy2]]
    q = gx^2*Sig[1][1] + 2*gx*gy*Sig[1][2] + gy^2*Sig[2][2]
    return q // n
end

@testset "Delta method ratio: variance and second-order bias" begin
    # 具体的な共分散/平均 (Rational 厳密): mu_x=2, mu_y=4 -> r=2。
    mux, muy = 2, 4
    r = muy // mux
    sx2, sy2, sxy = 1, 9, 1
    n = 10

    @test r == 2
    # Var ~ [9 - 2*2*1 + 4*1]/(10*4) = 9/40。
    @test delta_var(r, mux, sx2, sxy, sy2, n) == 9//40
    @test delta_var_gradient(r, mux, sx2, sxy, sy2, n) == 9//40
    # Bias ~ (2*1 - 1)/(10*4) = 1/40。
    @test delta_bias(r, mux, sx2, sxy, n) == 1//40

    # 独立 (sxy=0): 小標本の比には上向き二次バイアス r sx2/(n mux^2)>0 (SNIS toy と同じ向き)。
    @test delta_bias(r, mux, sx2, 0, n) == 1//20
    @test delta_bias(r, mux, sx2, 0, n) > 0
    @test delta_var(r, mux, sx2, 0, sy2, n) == 13//40

    # 強い共変 (hedge): sxy = r sx2 なら二次バイアスは 0 になり残差分散も縮む。
    sxy_hedge = r * sx2
    @test delta_bias(r, mux, sx2, sxy_hedge, n) == 0
    @test delta_var(r, mux, sx2, sxy_hedge, sy2, n) < delta_var(r, mux, sx2, sxy, sy2, n)

    # n スケーリング: Var/Bias とも 1/n で減衰 (漸近近似)。
    v10 = delta_var(r, mux, sx2, sxy, sy2, 10)
    v100 = delta_var(r, mux, sx2, sxy, sy2, 100)
    b10 = delta_bias(r, mux, sx2, sxy, 10)
    b100 = delta_bias(r, mux, sx2, sxy, 100)
    @test isapprox(v100, v10/10; atol=1e-12)
    @test isapprox(b100, b10/10; atol=1e-12)

    @printf("Delta ratio: r=%s Var~%s/n-formula n=10 -> %.5f; bias~%.5f; independent bias=%.5f (>0); hedge bias=0\n",
            string(r), "9/(4n)", Float64(delta_var(r,mux,sx2,sxy,sy2,n)),
            Float64(delta_bias(r,mux,sx2,sxy,n)), Float64(delta_bias(r,mux,sx2,0,n)))
end
