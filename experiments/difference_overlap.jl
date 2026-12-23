# julia --startup-file=no experiments/difference_overlap.jl
# 雑音が独立な標準正規であっても、差分の窓は重なる。
using Test, LinearAlgebra

function difference_form(n)
    @assert n >= 3
    D = zeros(Int, n-2, n)
    for i in axes(D, 1)
        D[i, i:i+2] .= (1, -2, 1)
    end
    return (D' * D) .// (6*(n-2))
end

# E[xᵀAx] = tr(A), Cov(xᵀAx,xᵀBx) = 2tr(AB) for symmetric A,B.
qcov(A, B) = 2 * tr(A * B)
function sample_form(n)
    P = Matrix{Int}(I, n, n) .- (1//n)
    return P ./ (n-1)
end

@testset "Independent tile and history" begin
    for n in 3:12
        m = n - 2
        B = difference_form(n)
        @test tr(B) == 1
        @test iszero(B * collect(1:n))
        @test qcov(B, B) == 2*(36m + 32*(m-1) + 2*max(m-2,0)) // (36m^2)
    end
    a = qcov(sample_form(4), sample_form(4))
    b = qcov(difference_form(8), difference_form(8))
    risk(w) = (1-w)^2*a + w^2*b
    @test b == 16//27
    @test a/(a+b) == 9//17
    @test risk(9//17) == 16//51 < risk(2//3)
end

@testset "Same temporal window" begin
    for n in (3, 4, 8, 10, 30, 100)
        A, B = sample_form(n), difference_form(n)
        w = (n-2)//(2n-3)
        C = (1-w)*A + w*B
        @test qcov(A,B) == qcov(A,A) == 2//(n-1)
        @test qcov(C,C) == qcov(A,A) + w^2*qcov(B-A,B-A)
        @test qcov(C,C) > qcov(A,A)
        if n == 4
            @test qcov(C,C) == 178//225
        end
    end
end
