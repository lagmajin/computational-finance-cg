# julia --startup-file=no experiments/binomial_replication_rn.jl
# ビノミアル 1 ステップ: 無裁定複製 (delta + 現金) とリスク中立確率による価格付け。
# RN 測度/Radon-Nikodym (rn_derivative_is.jl), Esscher 傾斜, 最小分散ヘッジ
# (hedge_ratio_basis_risk.jl) の基礎にあるデリバティブ価格付けの厳密 core。
using Test, Printf

@testset "Binomial replication and risk-neutral price" begin
    S0 = 100
    u, d = 2, 1//2
    r = 0
    K = 100
    Su, Sd = S0*u, S0*d
    fu = max(Su-K, 0)   # 100
    fd = max(Sd-K, 0)   # 0
    @test fu == 100 && fd == 0

    # 複製: Delta 株 + B 現金 (B<0 は借入)。
    Delta = (fu-fd)/(Su-Sd)
    B = (fu - Delta*Su)/(1+r)
    V0 = Delta*S0 + B
    @test Delta == 2//3
    @test B == -100//3
    @test V0 == 100//3
    # 複製ポートフォリオの up/down 価値がペイオフに一致。
    @test Delta*Su + B*(1+r) == fu
    @test Delta*Sd + B*(1+r) == fd

    # リスク中立確率と期待割引価格は複製コストと一致。
    p = (1+r-d)/(u-d)
    @test p == 1//3
    rn_price = (p*fu + (1-p)*fd)/(1+r)
    @test rn_price == 100//3
    @test rn_price == V0

    @printf("Delta=%s B=%s V0=RN price=%s, p=%s; exact replication up/down\n",
            string(Delta), string(B), string(V0), string(p))
end
