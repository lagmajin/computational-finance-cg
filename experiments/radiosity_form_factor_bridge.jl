# julia --startup-file=no experiments/radiosity_form_factor_bridge.jl
# FE->CG 橋渡し (拡散大域照明 / radiosity): 形態係数 (form factor) 行列輸送の exact core。
#
# フォトン/KDE・経路 RR・体積 free-flight とは別の、面の拡散相互反射による古典 GI アルゴリズム。
# 3 個の等面積拡散パッチが理想対称囲いをなし全相互可視・自己可視なし: F_ii=0, F_ij=1/2 (i!=j)。
# F は行和 1 (囲い) かつ対称 (等面積の相反性 A_i F_ij = A_j F_ji)。
# 共通 albedo rho, 放出 E=(1,0,0) のとき radiosity 方程式 B = E + rho F B。
# 2<->3 対称から B2=B3=b, B1=a と置くと:
#   a = 1 + rho b,  b = (rho/2) a + (rho/2) b
#   -> a=(2-rho)/((2+rho)(1-rho)), b=rho/((2+rho)(1-rho))
# Neumann/resolvent B=(I-rho F)^{-1} E = sum (rho F)^k E は 0<=rho<1 で収束 (F は行確率的,
# スペクトル半径 1, rho F のスペクトル半径 rho<1)。閉じた囲いで rho=1 は吸収が無くエネルギーが
# 蓄積し有限の定常 radiosity にならない (級数発散)。
#
# FE/応用数学対応: 線形 input-output / Leontief 的な行列 resolvent, マルコフ遷移・PageRank 的な
# 定常, Neumann/Feynman-Kac/割引 resolvent (volume_freeflight_feynman_kac_bridge,
# light_path_rr_bridge, 年金/永久債の幾何 PV), Gauss-Seidel/Jacobi shooting・べき乗反復。
# 実トレーサでは F_ij は幾何/可視性から MC 推定 (ray-cast) され、非対称パッチ・スペクトル RGB・
# 非 Lambert BSDF・大規模線形 solve/progressive refinement はクラウド/実測側。
using Test, Printf

# 3x3 形態係数行列: 対角 0, 非対角 1/2 (等面積・対称囲い, 全相互可視)。
const F = [0//1 1//2 1//2;
           1//2 0//1 1//2;
           1//2 1//2 0//1]

# 共通 albedo rho, E=(1,0,0) の対称削減による閉形式 radiosity。
radiosity_a(rho) = (2-rho)/((2+rho)*(1-rho))   # emitter patch 1
radiosity_b(rho) = rho/((2+rho)*(1-rho))       # receiver patches 2,3

@testset "Radiosity form-factor: exact 3-patch diffuse GI, color bleeding, energy" begin
    # --- F の構造: 対角 0, 非対角 1/2, 行和 1, 対称 (相反性) ---
    @test all(F[i,i] == 0 for i in 1:3)
    for i in 1:3
        @test sum(F[i,:]) == 1
        for j in 1:3
            @test F[i,j] == F[j,i]
        end
    end
    @test F[1,2] == 1//2 && F[2,3] == 1//2 && F[1,3] == 1//2

    # --- Jacobi/power 反復 B_{m+1}=E+rho F B_m, B0=0, rho=1/2: 最初の shooting ---
    rho0 = 1//2
    E = [1//1, 0//1, 0//1]
    B1 = copy(E)                                   # B1 = E + rho F B0, B0=0 -> E
    Fcol1 = [F[1,1], F[2,1], F[3,1]]               # F*(1,0,0) = 第1列 = (0,1/2,1/2)
    B2 = E + rho0*Fcol1
    @test B1 == [1//1, 0//1, 0//1]
    @test Fcol1 == [0//1, 1//2, 1//2]
    @test B2 == [1//1, 1//4, 1//4]                 # 初回 bounce で patch2,3 に 1/4 ずつ
    @test all(B2 .>= B1)                           # Neumann 部分和は下から単調増加

    # --- 閉形式定常解と radiosity 方程式 B = E + rho F B の成分検算 (2 つの rho) ---
    for (rho, a_exp, b_exp) in ((1//2, 6//5, 2//5), (1//3, 15//14, 3//14))
        a = radiosity_a(rho)
        b = radiosity_b(rho)
        @test a == a_exp
        @test b == b_exp
        B = [a, b, b]
        @test B[2] == B[3]                         # 2<->3 対称
        fb1 = b                                    # (F B)_1 = (1/2)b+(1/2)b
        fb2 = (a+b)/2                              # (F B)_2 = (1/2)a+(1/2)b = (F B)_3
        @test a == E[1] + rho*fb1                  # patch 1 (emitter)
        @test b == E[2] + rho*fb2                  # patch 2 (E2=0, 間接光のみ)
        @test b == E[3] + rho*fb2                  # patch 3 (E3=0), 同じ
        # color bleeding: 非発光 patch 2,3 が patch1 の相互反射で正の radiosity を持つ。
        @test E[2] == 0 && E[3] == 0
        @test B[2] > 0 && B[3] > 0
        # 閉じた損失あり囲いの定常エネルギー保存: 吸収 (1-rho)ΣB = 放出 ΣE = 1。
        @test (1-rho)*sum(B) == sum(E) == 1
        # Neumann/resolvent 収束は 0<=rho<1 (rho F のスペクトル半径 rho)。rho=1 は非有限。
        @test rho < 1
    end

    @test radiosity_a(1//2) == 6//5
    @test radiosity_b(1//2) == 2//5

    @printf("Radiosity form-factor bridge: 3-patch symmetric enclosure F off-diag 1/2; rho=1/2 E=(1,0,0) -> B=(%s,%s,%s), color bleed B2=B3>0; absorbed=(1-rho) sum B=sum E=1; Jacobi B2=(1,1/4,1/4) -> Neumann/resolvent limit\n",
            string(6//5), string(2//5), string(2//5))
end
