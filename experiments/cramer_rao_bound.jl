# julia --startup-file=no experiments/cramer_rao_bound.jl
# Cramér-Rao 下限 (Fisher 情報量と効率) exact core。
# モデル p の Fisher 情報 I(p)=E[(d log f/dp)^2]。n iid では nI、不偏推定量の分散は
#   Var >= 1/(n I(p))。Bernoulli なら I(p)=1/[p(1-p)]、下限 p(1-p)/n で標本平均が達成 (効率的)。
# bernoulli_fisher_pilot は I をパイロット配分に使う側、ここは下限・効率・達成の定理側。
# MC/IS の分散・ESS・Kish ESS・制御変数と同じ「情報あたり分散」の基礎不等式。Rao-Blackwell/
# delta-method/Cauchy-Schwarz と接続。Poisson でも I=1/λ、標本平均が λ/n を達成する。
using Test, Printf

bernoulli_fisher(p) = 1/(p*(1-p))          # p Rational -> Rational 除算
crlb_bernoulli(p, n) = p*(1-p)/n
bernoulli_mean_var(p, n) = p*(1-p)/n       # 標本平均 Xbar の分散 (達成)

poisson_fisher(lam) = 1/lam
crlb_poisson(lam, n) = lam/n
poisson_mean_var(lam, n) = lam/n

@testset "Cramer-Rao: Fisher information, bound, and efficient attainment" begin
    p = 1//3
    # I(1/3)=1/((1/3)(2/3))=9/2; p(1-p)=2/9。
    @test p*(1-p) == 2//9
    @test bernoulli_fisher(p) == 9//2
    @test bernoulli_fisher(1//2) == 4       # p=1/2 で情報は最小 (分散が最大)
    @test bernoulli_fisher(1//3) > bernoulli_fisher(1//2)  # 端ほど I 大

    # n サンプルの下限と標本平均の分散 (効率的達成)。
    @test crlb_bernoulli(p, 1) == 2//9
    @test crlb_bernoulli(p, 9) == 2//81
    for n in (1, 4, 9, 16)
        @test bernoulli_mean_var(p, n) == crlb_bernoulli(p, n)
    end
    # n 増で下限は単調減少。
    @test crlb_bernoulli(p, 18) < crlb_bernoulli(p, 9)

    # Poisson: I=1/λ、CRLB λ/n を標本平均が達成。
    lam = 3//1
    @test poisson_fisher(lam) == 1//3
    for n in (1, 5, 10)
        @test poisson_mean_var(lam, n) == crlb_poisson(lam, n) == lam/n
    end

    @printf("Cramer-Rao: Bernoulli p=%s I=%s, CRLB p(1-p)/n=%s attained by mean; I minimized at p=1/2 (=4); Poisson lambda=%s bound lambda/n attained\n",
            string(p), string(bernoulli_fisher(p)), string(crlb_bernoulli(p,9)), string(lam))
end
