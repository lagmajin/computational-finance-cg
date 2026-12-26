# julia --startup-file=no experiments/euler_totient.jl
# Euler のトーシェント関数 φ(n) exact core。
# φ(n)=1..n で gcd(k,n)=1 となる k の個数。全 k を gcd 列挙して数える。
# 素数 p で φ(p)=p-1、異なる素数 p,q で φ(pq)=(p-1)(q-1)。
# RSA の φ(n)=(p-1)(q-1) (rsa_toy) の数論的関数で、Fermat/Diffie-Hellman とも接続。
using Test, Printf

euler_phi(n) = count(k -> gcd(k, n) == 1, 1:n)

@testset "Euler totient: gcd enumeration, prime and product formulas" begin
    @test euler_phi(1) == 1

    # 素数 p: φ(p)=p-1。
    for p in (5, 7, 11, 13)
        @test euler_phi(p) == p - 1
    end

    # 素数冪・合成数の既知値。
    @test euler_phi(9) == 6      # 1,2,4,5,7,8
    @test euler_phi(15) == 8

    # 異なる素数の積 pq: φ(pq)=(p-1)(q-1) (RSA の n=pq)。
    p, q = 3, 5
    @test euler_phi(p*q) == (p-1)*(q-1)
    @test euler_phi(15) == 8

    @printf("Euler phi: gcd enumeration; phi(5)=%s phi(9)=%s phi(15)=phi(3*5)=%s=(3-1)(5-1); RSA phi(pq)=(p-1)(q-1)\n",
            string(euler_phi(5)), string(euler_phi(9)), string(euler_phi(15)))
end
