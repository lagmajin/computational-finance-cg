# julia --startup-file=no experiments/frechet_copula_bounds.jl
# コピュラ依存の Fréchet-Hoeffding 境界 (金融の信用/カウンターパーティリスク, CDO)。
# 任意の 2 変量コピュラ C(u,v) は W(u,v)=max(u+v-1,0) <= C <= M(u,v)=min(u,v)。
# M は comonotonic (完全正依存), W は countermonotonic (完全負依存),
# 独立コピュラ Pi=uv はその間。Spearman +1/-1/0 の関数レベルの基礎。
using Test, Printf

M_cop(u, v) = min(u, v)
W_cop(u, v) = max(u + v - 1, 0)
Pi_cop(u, v) = u*v

@testset "Frechet-Hoeffding copula bounds" begin
    pts = ((1//2,1//2), (1//3,2//3), (7//10,4//5), (1//5,3//10), (1,2//5), (0,3//5))
    for (u, v) in pts
        lo, mid, hi = W_cop(u,v), Pi_cop(u,v), M_cop(u,v)
        @test lo <= mid <= hi
    end

    # 厳密値: (1/2,1/2): W=0, Pi=1/4, M=1/2。
    @test W_cop(1//2,1//2) == 0
    @test Pi_cop(1//2,1//2) == 1//4
    @test M_cop(1//2,1//2) == 1//2
    # (7/10,4/5): W=1/2, Pi=14/25, M=7/10 で 1/2 <= 14/25 <= 7/10。
    @test W_cop(7//10,4//5) == 1//2
    @test Pi_cop(7//10,4//5) == 14//25
    @test M_cop(7//10,4//5) == 7//10
    # 完全情報の境界 u=1 または v=1 で W=Pi=M=残りの確率。
    @test W_cop(1,2//5) == Pi_cop(1,2//5) == M_cop(1,2//5) == 2//5
    @test W_cop(0,3//5) == Pi_cop(0,3//5) == M_cop(0,3//5) == 0

    # comonotonic M(u,u)=u, countermonotonic W(u,1-u)=0 (対偶の完全負依存)。
    for u in (1//3, 1//2, 4//5)
        @test M_cop(u,u) == u
        @test W_cop(u, 1-u) == 0
    end

    @printf("Frechet bounds W=max(u+v-1,0) <= Pi=uv <= M=min(u,v) hold for all %d test points\n",
            length(pts))
end
