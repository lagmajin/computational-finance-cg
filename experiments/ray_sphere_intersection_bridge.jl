# julia --startup-file=no experiments/ray_sphere_intersection_bridge.jl
# レイトレーサ基本プリミティブ: レイ–球 交差の二次方程式・判別式・最近正根・法線・反射。
#
# レイ O+tD (D は単位ベクトルとは限らない) と中心 C・半径 R の球:
#   |O+tD-C|^2 = R^2  ->  a t^2 + b t + c = 0,
#   a=D·D, b=2 D·(O-C), c=(O-C)·(O-C)-R^2, 判別式 Δ=b^2-4ac。
# Δ<0 は交差なし、Δ=0 は接線、Δ>0 は2根。前方 (t>0) の最小根が最初のヒット。
# ヒット点 P=O+tD、外向き法線 n=(P-C)/R、反射方向 r=D-2(D·n)n。
# ここでは設計した整数座標で根が 4,8,6,2 等のきれいな値になる例を Float64 で検算する
# (sqrt(16)=4 等は Float でも誤差なし)。FE 確率過程の「次の事象までの距離」(exponential_race /
# freeflight_collision の確率的次衝突) に対し、レイ交差は決定論的な最近表面距離を求める対応物。
using Test, Printf

dot3(a,b) = a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
sub3(a,b) = (a[1]-b[1], a[2]-b[2], a[3]-b[3])
add3(a,b) = (a[1]+b[1], a[2]+b[2], a[3]+b[3])
scale3(a,s) = (a[1]*s, a[2]*s, a[3]*s)

"Returns (hit, t_nearest_positive_or_nothing, discriminant)."
function ray_sphere(o, d, c, R)
    oc = sub3(o, c)
    a = dot3(d, d)
    b = 2*dot3(oc, d)
    cc = dot3(oc, oc) - R*R
    disc = b*b - 4*a*cc
    disc < 0 && return (hit=false, t=nothing, disc=disc)
    sq = sqrt(max(0.0, disc))
    roots = ((-b - sq)/(2a), (-b + sq)/(2a))
    forward = filter(t -> t > 1e-10, collect(roots))
    isempty(forward) && return (hit=false, t=nothing, disc=disc)
    return (hit=true, t=minimum(forward), disc=disc)
end

hit_point(o,d,t) = add3(o, scale3(d,t))
normal_at(p,c,R) = scale3(sub3(p,c), 1/R)
reflect_dir(d,n) = sub3(d, scale3(n, 2*dot3(d,n)))

@testset "Ray-sphere: quadratic roots, discriminant cases, nearest hit, normal, reflection" begin
    veq(a,b) = abs(a[1]-b[1]) <= 1e-9 && abs(a[2]-b[2]) <= 1e-9 && abs(a[3]-b[3]) <= 1e-9
    C = (0.0,0.0,0.0); R = 2.0; D = (0.0,0.0,1.0)

    # 1) 正面から中心へ: O=(0,0,-6)。a=1,b=-12,c=32,Δ=16, 根 4(近),8(遠)。
    r1 = ray_sphere((0,0,-6.0), D, C, R)
    @test r1.hit
    @test r1.disc ≈ 16.0 atol=1e-12
    @test r1.t ≈ 4.0 atol=1e-12
    p1 = hit_point((0,0,-6.0), D, r1.t)
    @test veq(p1, (0.0,0.0,-2.0))
    n1 = normal_at(p1, C, R)
    @test veq(n1, (0.0,0.0,-1.0))
    @test dot3(n1,n1) ≈ 1.0 atol=1e-12
    refl = reflect_dir(D, n1)
    @test veq(refl, (0.0,0.0,-1.0))     # 底面で反射して -z へ戻る

    # 2) ミス: 中心から横へ 5 ずれた平行レイ。Δ=-84。
    r2 = ray_sphere((5,0,-6.0), D, C, R)
    @test !r2.hit
    @test r2.disc ≈ -84.0 atol=1e-12

    # 3) 接線: x=2 のレイが球 (R=2) に接する。Δ=0, t=6, 点 (2,0,0), 法線 +x。
    r3 = ray_sphere((2,0,-6.0), D, C, R)
    @test r3.hit
    @test r3.disc ≈ 0.0 atol=1e-10
    @test r3.t ≈ 6.0 atol=1e-10
    p3 = hit_point((2,0,-6.0), D, r3.t)
    @test veq(p3, (2.0,0.0,0.0))
    @test veq(normal_at(p3,C,R), (1.0,0.0,0.0))

    # 4) 球内部から: O=中心。根 -2,2、前方の出口 t=2。
    r4 = ray_sphere((0,0,0.0), D, C, R)
    @test r4.hit
    @test r4.t ≈ 2.0 atol=1e-12
    p4 = hit_point((0,0,0.0), D, r4.t)
    @test veq(p4, (0.0,0.0,2.0))
    @test veq(normal_at(p4,C,R), (0.0,0.0,1.0))

    # 5) 球から離れる向き (D=-z): Δ>0 でも根は両方負 -> 前方ヒットなし。
    r5 = ray_sphere((0,0,-6.0), (0,0,-1.0), C, R)
    @test !r5.hit
    @test r5.disc ≈ 16.0 atol=1e-12

    # ヒット点は必ず球面上 (|P-C|=R)。
    for (o,t) in (((0,0,-6.0),r1.t), ((2,0,-6.0),r3.t), ((0,0,0.0),r4.t))
        P = hit_point(o,D,t)
        @test sqrt(dot3(sub3(P,C), sub3(P,C))) ≈ R atol=1e-10
    end

    @printf("Ray-sphere bridge: front t=%.1f (P=(0,0,-2), reflect -z), miss disc=%.0f, tangent t=%.0f, inside exit t=%.0f, away no-forward-hit\n",
            r1.t, r2.disc, r3.t, r4.t)
end
