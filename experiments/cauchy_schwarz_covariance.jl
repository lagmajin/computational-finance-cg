# julia --startup-file=no experiments/cauchy_schwarz_covariance.jl
# Cauchy-Schwarz 不等式 Cov(X,Y)^2 <= Var(X) Var(Y) と相関 |rho|<=1 の exact core。
# 線形代数の根本不等式で、hedge_ratio_basis_risk / control_variate_linear /
# markowitz_frontier / capm_sml_alpha / kish_ess / convex order の Cov/Var・相関・
# 重み・分散比の背後にある。等号は Y=aX+b の完全線形 (|rho|=1)。2x2 Bernoulli 同時分布で
# 独立・完全正/負相関・非完全相関を厳密 Rational 検算する。
using Test, Printf

# 2x2 同時分布: (x,y)=(0,0)=a,(0,1)=b,(1,0)=c,(1,1)=d, a+b+c+d=1。
function bernoulli_moments(a, b, c, d)
    pX = c + d          # P(X=1)
    pY = b + d          # P(Y=1)
    joint = d           # P(X=1,Y=1)
    cov = joint - pX*pY
    vx = pX*(1-pX)
    vy = pY*(1-pY)
    return (pX=pX, pY=pY, cov=cov, vx=vx, vy=vy)
end

cs_gap(m) = m.vx*m.vy - m.cov^2     # >= 0 (Rational)
corr_exact(m) = m.cov / sqrt(m.vx*m.vy)  # sqrt が Rational になる等号/平方ケースで使用

@testset "Cauchy-Schwarz: covariance bound, correlation, equality cases" begin
    # 独立 a=b=c=d=1/4: Cov=0, rho=0。
    mi = bernoulli_moments(1//4, 1//4, 1//4, 1//4)
    @test mi.pX == mi.pY == 1//2
    @test mi.cov == 0
    @test mi.vx == mi.vy == 1//4
    @test cs_gap(mi) == 1//16
    @test corr_exact(mi) == 0

    # 完全正相関 (comonotonic): b=c=0, a=d=1/2 -> Cov^2=VarX VarY, rho=+1。
    mp = bernoulli_moments(1//2, 0//1, 0//1, 1//2)
    @test mp.cov == 1//4
    @test mp.cov^2 == mp.vx*mp.vy == 1//16
    @test cs_gap(mp) == 0
    @test corr_exact(mp) == 1

    # 完全負相関 (countermonotonic): a=d=0, b=c=1/2 -> rho=-1, |rho|=1。
    mn = bernoulli_moments(0//1, 1//2, 1//2, 0//1)
    @test mn.cov == -1//4
    @test mn.cov^2 == mn.vx*mn.vy == 1//16
    @test cs_gap(mn) == 0
    @test corr_exact(mn) == -1

    # 非完全な正相関: a=b=c=1/8, d=5/8 (和=1)。Cov=1/16, VarX=VarY=3/16, rho=1/3。
    ms = bernoulli_moments(1//8, 1//8, 1//8, 5//8)
    @test ms.pX == ms.pY == 3//4
    @test ms.cov == 1//16
    @test ms.vx == ms.vy == 3//16
    @test ms.cov^2 == 1//256
    @test ms.vx*ms.vy == 9//256
    @test cs_gap(ms) == 8//256 == 1//32
    @test ms.cov^2 < ms.vx*ms.vy
    @test isapprox(corr_exact(ms), 1/3; atol=1e-12)  # sqrt は Float 経由; 1/3 は Float 非厳密
    @test abs(corr_exact(ms)) < 1

    # 全ケースで CS 不等式 Cov^2 <= VarX VarY と |rho|<=1。
    for m in (mi, mp, mn, ms)
        @test cs_gap(m) >= 0
        @test m.cov^2 <= m.vx*m.vy
    end

    @printf("Cauchy-Schwarz: indep cov=%s gap=%s; comon cov=%s rho=+1 gap=0; counter cov=%s rho=-1; noisy cov=%s rho=1/3 gap=%s (>0 strict)\n",
            string(mi.cov), string(cs_gap(mi)), string(mp.cov),
            string(mn.cov), string(ms.cov), string(cs_gap(ms)))
end
