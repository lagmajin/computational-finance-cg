# julia --startup-file=no experiments/birnbaum_importance_bridge.jl
# 信頼性/性能工学: コヒーレントシステムの Birnbaum コンポーネント重要度と k-out-of-n 冗長系。
# availability_reliability.jl (MTTF/(MTTF+MTTR), 直列/並列 availability), max_flow_min_cut
# (ネットワーク bottleneck), erlang_b/c (容量/ブロック・待ち) と違い、ここは構造関数 φ と
# 「どの部品/経路の信頼性改善がシステム信頼性を最も上げるか」の重要度・冗長設計の exact core。
#
# iid 部品の信頼性 p, k-out-of-n:G システム (n 個中 k 個以上動作でシステム動作):
#   R(n,k,p) = Σ_{j=k}^n C(n,j) p^j (1-p)^{n-j}。
# 直列は n-out-of-n (k=n): p^n、並列は 1-out-of-n (k=1): 1-(1-p)^n として統一される。
# Birnbaum 重要度 I_B(i)=R(i 強制 on)-R(i 強制 off)。iid 対称 k-out-of-n では他 n-1 個が
# ちょうど k-1 個動く「臨界」確率:
#   I_B = C(n-1,k-1) p^{k-1} (1-p)^{n-k}。
# 構造的重要度は p=1/2 の Birnbaum = C(n-1,k-1)/2^{n-1} (臨界構成の割合)。
# 直列 (k=n): I_B=p^{n-1} (他が全て動くとき自分が臨界); 並列 (k=1): I_B=(1-p)^{n-1}
# (他が全て失敗のときだけ自分が臨界)。高信頼 p では直列ノードの重要度 >> 並列冗長ノードで、
# GPU/レンダノード・経路生存・容量設計の「どこを冗長/強化するか」の OR 原則を与える。
using Test

# k-out-of-n:G 信頼性 (空区間 k>n は 0)。p は Rational で exact。
function kn_reliability(n, k, p)
    s = zero(p)
    for j in k:n
        s += binomial(n, j)*p^j*(1-p)^(n-j)
    end
    return s
end

# Birnbaum 重要度 (k-out-of-n iid 対称系): 他 n-1 がちょうど k-1 個動く確率。
birnbaum_kn(n, k, p) = binomial(n-1, k-1)*p^(k-1)*(1-p)^(n-k)

@testset "Birnbaum importance and k-out-of-n redundancy exact core" begin
    n, k = 3, 2                       # 2-out-of-3:G (多数決/TMR 冗長)

    # --- p=1/2: 多数決信頼性 1/2, 直列 1/8, 並列 7/8; 重要度 1/2, 強制 on/off 3/4 vs 1/4 ---
    p = 1//2
    R_half = kn_reliability(n, k, p)
    @test R_half == 1//2              # 3/8 + 1/8
    @test kn_reliability(n, n, p) == p^n == 1//8    # 直列
    @test kn_reliability(n, 1, p) == 1-(1-p)^n == 7//8  # 並列

    B_half = birnbaum_kn(n, k, p)
    @test B_half == 1//2
    R_on  = kn_reliability(n-1, k-1, p)   # i 強制 on: 残り2個中 ≥1
    R_off = kn_reliability(n-1, k, p)     # i 強制 off: 残り2個が両方必要
    @test R_on == 1-(1-p)^2 == 3//4
    @test R_off == p^2 == 1//4
    @test R_on - R_off == B_half
    # 構造的重要度 = 臨界構成 C(2,1)/2^{2} = 2/4 = 1/2 (p=1/2 の Birnbaum と一致)。
    @test birnbaum_kn(n, k, 1//2) == binomial(n-1, k-1)//2^(n-1) == 1//2

    # --- p=9/10 高信頼部品: 多数決 243/250, 重要度 9/50, 強制 on/off 99/100 vs 81/100 ---
    ph = 9//10
    R_hi = kn_reliability(n, k, ph)
    @test R_hi == 243//250            # 3 p²(1-p)+p³ = 243/1000+729/1000
    B_hi = birnbaum_kn(n, k, ph)
    @test B_hi == 9//50               # 2 p (1-p)
    R_on_h  = kn_reliability(n-1, k-1, ph)
    R_off_h = kn_reliability(n-1, k, ph)
    @test R_on_h == 1-(1-ph)^2 == 99//100
    @test R_off_h == ph^2 == 81//100
    @test R_on_h - R_off_h == B_hi

    # 直列/並列の重要度 (一般 k=n / k=1): 直列 p^{n-1}, 並列 (1-p)^{n-1}。
    @test birnbaum_kn(n, n, ph) == ph^(n-1) == 81//100   # 直列: 他が全て動くと自分が臨界
    @test birnbaum_kn(n, 1, ph) == (1-ph)^(n-1) == 1//100 # 並列: 他が全失敗時のみ臨界
    @test birnbaum_kn(n, n, 1//2) == 1//4
    @test birnbaum_kn(n, 1, 1//2) == 1//4
    # 高信頼時、直列ノードの改善重要度は並列冗長ノードより遥かに大きい (冗長設計の原則)。
    @test birnbaum_kn(n, n, ph) > birnbaum_kn(n, 1, ph)

    println("Birnbaum/k-out-of-n: 2-of-3 R(p=1/2)=", string(R_half),
            " B=", string(B_half), " (on/off ", string(R_on), "/", string(R_off), ");",
            " p=9/10 R=", string(R_hi), " B=", string(B_hi),
            " (on/off ", string(R_on_h), "/", string(R_off_h), ");",
            " series importance 81/100 >> parallel 1/100 at high p")
end
