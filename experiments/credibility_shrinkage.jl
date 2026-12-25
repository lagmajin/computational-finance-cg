# julia --startup-file=no experiments/credibility_shrinkage.jl
# Bühlmann 信用理論 (credibility / 経験的ベイズ縮小) の exact core。
# 潜在クラス Θ (光源・タイル・材料・画素履歴) の真の平均 m_Θ を、n 個の短い個別観測 X̄ と
# 全体平均 μ の線形凸結合 m̂ = z X̄ + (1-z) μ で推定する。最適信用度は within/between 分散成分
#   v = E[Var(X|Θ)],  a = Var(E[X|Θ])
# から  z = na/(na+v) = n/(n+k), k = v/a  と決まる。保険の経験料率 (experience rating) の古典。
# cov_shrinkage_blue.jl の共分散/BLUE 縮小とは別に、平均推定の階層的縮小を分散成分から与える。
using Test, Printf

# 離散 2 クラス等確率モデル: Θ=1,2 が各 1/2、E[X|Θ=θ]=m_θ、X=m_θ±1 が各 1/2。
# 4 個の (m_Θ, X) 結果は等確率 1/4。CG では Θ=光源/タイル/材料クラス、X=短い履歴・pilot 観測。
const outcomes = (
    (m = 1//1, x = 0//1),   # Θ=1, 低側
    (m = 1//1, x = 2//1),   # Θ=1, 高側
    (m = 3//1, x = 2//1),   # Θ=2, 低側
    (m = 3//1, x = 4//1),   # Θ=2, 高側
)
const P = 1//4

mean_m = sum(P * o.m for o in outcomes)                          # E[m_Θ] = μ
mean_x = sum(P * o.x for o in outcomes)                          # E[X] = μ
a = sum(P * (o.m - mean_m)^2 for o in outcomes)                 # between: Var(m_Θ)
v = sum(P * (o.x - o.m)^2 for o in outcomes)                     # within: E[Var(X|Θ)]
var_x = sum(P * (o.x - mean_x)^2 for o in outcomes)              # Var(X) = a + v
cov_mx = sum(P * (o.m - mean_m) * (o.x - mean_x) for o in outcomes)  # Cov(m_Θ, X) = a
k = v / a                                                        # 擬似カウント (prior の強さ)

# n 個の iid 個別観測の平均 X̄: E[X̄|Θ]=m_Θ, Var(X̄|Θ)=v/n, Cov(m_Θ, X̄)=a。
cred_z(n) = n * a / (n * a + v)          # 信用度 z = a/(a+v/n) = na/(na+v) = n/(n+k)
cred_mse(n) = a * v / (n * a + v)        # 最小 MSE = av/(na+v) = a(1-z)

# n=1 の任意 affine 推定 f_β = (1-β)μ + β X を全 4 点で列挙した MSE。
function affine_mse_enum(beta)
    intercept = (1 - beta) * mean_m
    sum(P * (intercept + beta * o.x - o.m)^2 for o in outcomes)
end
# 正規方程式からの閉形式 (n=1): 誤差 = β(X-m) + (1-β)(μ-m) で直交項が消え、β²v + (1-β)²a。
affine_mse_formula(beta) = beta^2 * v + (1 - beta)^2 * a

@testset "Bühlmann credibility exact core" begin
    # モーメントと分散分解 (law of total variance / covariance)。
    @test mean_m == 2
    @test mean_x == 2
    @test a == 1
    @test v == 1
    @test k == 1
    @test var_x == 2
    @test var_x == a + v
    @test cov_mx == 1
    @test cov_mx == a

    # 信用度 z = n/(n+k), k=v/a=1。
    @test cred_z(1) == 1//2
    @test cred_z(2) == 2//3
    @test cred_z(3) == 3//4
    @test cred_z(10) == 10//11

    # 最適信用度での MSE = av/(na+v) = a(1-z) = 1/(n+1)。両極端を下回る。
    for n in (1, 2, 3, 10)
        z = cred_z(n)
        mse_blend = (1 - z)^2 * a + z^2 * (v / n)
        @test mse_blend == cred_mse(n)
        @test cred_mse(n) == a * (1 - z)
        @test cred_mse(n) == 1//(n + 1)
        @test cred_mse(n) <= a          # 全体平均のみ z=0 の MSE = a
        @test cred_mse(n) <= v / n      # 個別平均のみ z=1 の MSE = v/n
    end

    # n=1: affine β の MSE は全列挙と閉形式が一致し、β=z=1/2 が最小。
    for beta in (0//1, 1//4, 1//2, 3//4, 1//1)
        @test affine_mse_enum(beta) == affine_mse_formula(beta)
    end
    @test affine_mse_enum(0//1) == 1     # 全体平均 μ=2 のみ
    @test affine_mse_enum(1//4) == 5//8
    @test affine_mse_enum(1//2) == 1//2  # credibility z=1/2
    @test affine_mse_enum(3//4) == 5//8
    @test affine_mse_enum(1//1) == 1     # 個別観測 X のみ
    @test affine_mse_enum(cred_z(1)) == cred_mse(1)
    @test affine_mse_enum(1//2) < affine_mse_enum(1//4)
    @test affine_mse_enum(1//2) < affine_mse_enum(3//4)
end

@printf("Bühlmann credibility k=v/a=%s: z(1,2,3)=%s,%s,%s MSE=%s,%s,%s; n=1 extremes (collective only / individual only) both MSE 1, optimal blend z=1/2 gives 1/2\n",
    string(k), string(cred_z(1)), string(cred_z(2)), string(cred_z(3)),
    string(cred_mse(1)), string(cred_mse(2)), string(cred_mse(3)))
