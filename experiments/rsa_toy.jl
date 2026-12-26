# julia --startup-file=no experiments/rsa_toy.jl
# RSA 公開鍵暗号の小さな exact/BigInt toy (数論・暗号; Hamming/Huffman/quicksort 系列の CS/classic)。
# 教科書の教育用数: p=61, q=53, n=pq=3233, φ=(p-1)(q-1)=3120, e=17 (gcd(e,φ)=1),
# 秘密鍵 d=e^{-1} mod φ=2753。暗号 c=m^e mod n、復号 m=c^d mod n。
# ed≡1 mod φ と Euler/CRT により m^ed≡m mod n となり復元する (p,q の倍数でも CRT で成立)。
# 金融/MC の推定手法ではなく、gcd・拡張 Euclid・modular inverse・累乗剰余の exact 整数コア。
# 実用は巨大素数 (≥2048bit) と OAEP パディングが要り、この小さい鍵は安全でない。
using Test, Printf

function powmod(a, exponent, modulus)
    a = mod(a, modulus)
    result = 1
    while exponent > 0
        if (exponent & 1) == 1
            result = mod(result * a, modulus)
        end
        a = mod(a * a, modulus)
        exponent >>= 1
    end
    return result
end

function egcd(a, b)
    if b == 0
        return (a, 1, 0)
    end
    g, x1, y1 = egcd(b, mod(a, b))
    return (g, y1, x1 - div(a, b)*y1)
end

function modinv(a, m)
    g, x, _ = egcd(a, m)
    g == 1 || error("not invertible")
    return mod(x, m)
end

@testset "RSA toy: key relation and encrypt/decrypt all small messages" begin
    p, q = 61, 53
    n = p*q
    phi = (p-1)*(q-1)
    e = 17

    @test n == 3233
    @test phi == 3120
    @test gcd(e, phi) == 1

    d = modinv(e, phi)
    @test d == 2753
    @test mod(e*d, phi) == 1

    # m=0..100 を暗号化→復号。53 と 61 (n の素因数) を含むが RSA は全 m で復元する。
    for m in 0:100
        c = powmod(m, e, n)
        @test powmod(c, d, n) == m
    end

    # 代表メッセージ: 暗号文は平文と異なり、復号で戻る。
    m = 42
    c = powmod(m, e, n)
    @test c != m
    @test powmod(c, d, n) == m

    @printf("RSA toy: p=%s q=%s n=%s phi=%s e=%s d=%s; ed mod phi=1; all m=0..100 encrypt/decrypt round-trip (c=%s for m=42)\n",
            string(p), string(q), string(n), string(phi), string(e), string(d), string(c))
end
