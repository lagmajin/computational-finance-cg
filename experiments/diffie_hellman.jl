# julia --startup-file=no experiments/diffie_hellman.jl
# Diffie-Hellman 鍵交換 exact core (離散対数問題)。
# 公開パラメータ (p,g)、秘密 a,b。公開値 A=g^a mod p, B=g^b mod p。
# 共有秘密 B^a mod p = A^b mod p = g^(ab) mod p。盗聴者は A,B,g,p から a,b を
# 離散対数で復元する必要がある (小さい p=23 は教育用で安全でない)。
# RSA (factoring, rsa_toy) と別の公開鍵基盤。べき乗剰余 powmod は RSA と同じく自己完結。
using Test, Printf

function powmod(base, exponent, modulus)
    a = mod(base, modulus)
    result = 1
    e = exponent
    while e > 0
        if (e & 1) == 1
            result = mod(result * a, modulus)
        end
        a = mod(a * a, modulus)
        e >>= 1
    end
    return result
end

@testset "Diffie-Hellman: shared secret agreement mod p" begin
    p, g = 23, 5
    a_priv, b_priv = 6, 15

    A = powmod(g, a_priv, p)
    B = powmod(g, b_priv, p)
    @test A == 8                       # 5^6 mod 23 = 8 (既知の教育用値)

    shared_A = powmod(B, a_priv, p)    # B^a
    shared_B = powmod(A, b_priv, p)    # A^b
    shared_gab = powmod(g, a_priv*b_priv, p)

    @test shared_A == shared_B == shared_gab
    @test shared_A != a_priv
    @test shared_A != b_priv
    # 公開値は秘密と異なる (教育用の小さい例)。
    @test A != a_priv
    @test B != b_priv

    @printf("Diffie-Hellman: p=%s g=%s A=g^a=%s B=g^b=%s; B^a=A^b=g^(ab)=%s shared; discrete-log hard (toy p small, insecure)\n",
            string(p), string(g), string(A), string(B), string(shared_A))
end
