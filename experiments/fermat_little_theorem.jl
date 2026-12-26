# julia --startup-file=no experiments/fermat_little_theorem.jl
# Fermat の小定理 exact core (数論/公開鍵の基礎)。
# p が素数で gcd(a,p)=1 なら a^(p-1) ≡ 1 (mod p)。
# べき乗剰余 powmod で検証。RSA (factoring/暗号化, rsa_toy)・Diffie-Hellman (離散対数/鍵交換,
# diffie_hellman) の背後にある素数・剰余原理。Fermat テストは素数の必要条件だが、
# 合成数でも 1 を返す a (Fermat 嘘つき, Carmichael 数) があり、1 は素数の証明ではない。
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

@testset "Fermat little theorem: a^(p-1)=1 mod p for primes, composite witness" begin
    # 素数 p と a=2 (gcd=1): 2^(p-1) mod p = 1。
    for p in (5, 7, 11, 13, 23)
        @test gcd(2, p) == 1
        @test powmod(2, p-1, p) == 1
    end

    # 合成数 9 に a=2: 2^8=256 ≡ 4 (mod 9) ≠1 -> 合成の証人 (witness)。
    n = 9
    @test gcd(2, n) == 1
    @test powmod(2, n-1, n) == 4
    @test powmod(2, n-1, n) != 1

    # p=5 の具体: 2^4=16 ≡1。
    @test powmod(2, 4, 5) == 1

    @printf("Fermat: primes 5,7,11,13,23 satisfy 2^(p-1)=1 mod p; composite 9 gives 2^8 mod9=4 (!=1) witness; liars/Carmichael mean 1 is not proof of primality\n")
end
