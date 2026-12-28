# julia --startup-file=no experiments/channel_data_processing_bridge.jl
# FE->MC/情報理論: 2値対称通信路 BSC の合成・ML 復号・尤度比/RN derivative と、データ処理不等式
# (相互情報量/チャネル容量は雑音処理で増えない) の exact+Float 検証。
#
# BSC(p): 入力 x∈{0,1}, 出力 y が誤り確率 p で反転する通信路。行列 A(p)=[[1-p,p],[p,1-p]]。
# 独立な BSC(p), BSC(q) の直列は誤りの XOR 合成 r=p(1-q)+(1-p)q の BSC(r)。p,q<1/2 なら
# r>=p (誤りは 1/2 へ加法) で H2(r)>=H2(p), 容量 C=1-H2 は C(r)<=C(p)。これはマルコフ
# X->Y->Z のデータ処理不等式 I(X;Z)<=I(X;Y) を BSC で exact/Float 検算する離散例。
#
# 尤度比/RN derivative: 一様事前・y=0 観測で x=0 の尤度 (1-p), x=1 の尤度 p。LR=(1-p)/p は
# 事後オッズ = 事前オッズ × LR (一様なので事後確率 1-p)。これは RN derivative dQ/dP・IS 尤度比
# (rn_derivative_is, esscher_tilt_is, zero_variance_is, lundberg の r^Y, RR の 1/q 補償重み,
# BL/RN 状態価格) と同じ Bayes/測度変換の骨格。
#
# FE<->CG/MC 対応: シーン/caustic 経路から画素への光輸送を雑音のある確率チャネルとみなすと、
# RR/IS/ESS・PF リサンプリング (particle_filter_smc)・Poisson/XOR 合成 (poisson_thinning,
# exponential_race)・CRN/OT/antithetic カップリング (optimal_transport_coupling,
# crn_paired_difference, antithetic_variates_pairing) は尤度比・サンプリング/カップリング・
# データ処理の情報論理の上にある。データ処理不等式は、clip/defensive mixture/CV hedge/リサンプリング
# といった後処理・カップリングが情報を新たに作れず、提案/測度・測定チャネル自体が悪い (aggressive
# RR の 1/q 重み・重い裾・ゼロヒット) と後処理だけでは回復に限界があることの情報論的理由。
# rr_robust_policy_study の clip/floor/CV・rr_efficiency_multiseed の q=0.25 ロト/ESS 縮退、
# findings §3 の疎有界スパイク・有効試行 n·p/T*=c/p と接続する。
#
# 区別: huffman_coding は雑音なしソース符号化/圧縮 (Kraft/Huffman) であり通信路容量・データ処理
# ではない; kelly_ce_kl/pinsker_kl_tv は KL/成長率と TV 境界で BSC の相互情報量・容量単調性とは別;
# rn_derivative/esscher/zero_var/lundberg/RR 1-q は尤度比重み (ここでは LR と事後オッズ)、
# poisson_thinning/exponential_race は Poisson/指数・XOR/superposition で BSC は Bernoulli XOR 合成。
# 注意: BSC は toy の離散メモリレス対称通信路。実光輸送/経路サンプリングは連続・状態的・相関・
# 重い裾でスカラー容量には収まらず、データ処理は情報 bound/類比でありトレーサの校正モデルではない。
# エントロピー/容量は log2 の Float (isapprox)、通信路行列・XOR 合成・ML 復号・LR は Rational exact。
using Test, Printf

bsc_matrix(p) = [1-p p; p 1-p]
h2(x) = (x <= 0 || x >= 1) ? zero(Float64) : (-x*log2(x) - (1-x)*log2(1-x))
capacity(p) = 1 - h2(Float64(p))

@testset "BSC composition, ML/LR decoding, data-processing contraction" begin
    p = 1//10
    q = 1//5

    # 通信路行列 (Rational)。
    A = bsc_matrix(p)
    B = bsc_matrix(q)
    @test A == [9//10 1//10; 1//10 9//10]
    @test B == [4//5 1//5; 1//5 4//5]

    # 直列合成 = 誤り XOR: r=p(1-q)+(1-p)q。行列積 A B = A(r) (BSC は対称で可換)。
    r = p*(1-q) + (1-p)*q
    @test r == 13//50
    AB = A*B
    Ar = bsc_matrix(r)
    @test AB == Ar
    @test AB[1,1] == 1-r && AB[1,2] == r && AB[2,1] == r && AB[2,2] == 1-r

    # ML/MAP 復号と尤度比/RN derivative: 一様事前, y=0 で x=0 の尤度 1-p, x=1 の尤度 p。
    LR = (1-p)/p
    post0 = 1-p                          # P(x=0|y=0), 一様・BSC 対称で ML 成功確率
    @test LR == 9
    @test post0 == 9//10
    @test post0/(1-post0) == LR          # 事後オッズ = 事前オッズ(1) × LR

    # エントロピー端点と既知値 (Float, 緩い atol)。
    @test isapprox(h2(0.5), 1.0; atol=1e-12)
    @test isapprox(h2(0.0), 0.0; atol=1e-12)
    @test isapprox(h2(1.0), 0.0; atol=1e-12)
    @test isapprox(h2(Float64(1//10)), 0.469; atol=2e-3)

    # データ処理: p,q<1/2 で合成 r は 1/2 へ近づき (0.1 -> 0.26), H 増・容量/相互情報量減。
    @test 0 < p < 1//2 && 0 < q < 1//2
    @test r > p && r < 1//2
    @test h2(Float64(r)) >= h2(Float64(p))
    Cp, Cr = capacity(p), capacity(r)
    @test Cr < Cp
    @test isapprox(Cp, 0.531; atol=5e-3)
    @test isapprox(Cr, 0.173; atol=5e-3)

    # 一様入力は BSC 容量達成入力: I(X;Y)=1-H(p)=C(p); 雑音処理で I(X;Z)<=I(X;Y)。
    I_XY = 1 - h2(Float64(p))
    I_XZ = 1 - h2(Float64(r))
    @test isapprox(I_XY, Cp; atol=1e-9)
    @test I_XZ <= I_XY

    @printf("BSC data-processing: p=%s q=%s composed r=%s; LR=%s MLpost=%s; C(p)=%.3f > C(r)=%.3f (noisy processing contracts mutual information)\n",
            string(p), string(q), string(r), string(LR), string(post0), Cp, Cr)
end
