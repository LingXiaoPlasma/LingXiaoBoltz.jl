using Test
using LinearAlgebra
using StaticArrays
using LingXiaoBoltz
using SummationByPartsOperators

@testset "GLL Basis (p=3, 4 nodes)" begin
    basis_f64 = gll_basis4(Float64)
    basis_f32 = gll_basis4(Float32)

    @test basis_f64.ξ[1] ≈ -1.0
    @test basis_f64.ξ[4] ≈ 1.0
    @test basis_f64.ξ[2] ≈ -1 / sqrt(5)
    @test basis_f64.ξ[3] ≈ 1 / sqrt(5)

    @test basis_f64.w[1] ≈ 1 / 6
    @test basis_f64.w[2] ≈ 5 / 6
    @test basis_f64.w[3] ≈ 5 / 6
    @test basis_f64.w[4] ≈ 1 / 6

    # 1. Summation-by-Parts (SBP) identity: M D + Dᵀ M = B = diag(-1, 0, 0, 1)
    M = Diagonal(Vector(basis_f64.w))
    D = Matrix(basis_f64.D)
    B = Diagonal([-1.0, 0.0, 0.0, 1.0])
    @test M * D + D' * M ≈ B atol = 1.0e-15

    # 2. Weak differentiation matrix: D_weak = -M⁻¹ Dᵀ M = D - M⁻¹ B
    Dw = Matrix(basis_f64.D_weak)
    @test Dw ≈ -inv(M) * D' * M atol = 1.0e-14
    @test Dw ≈ D - inv(M) * B atol = 1.0e-14

    # 3. Exact quadrature for polynomials up to degree 2p - 1 = 5
    ξ = basis_f64.ξ
    w = basis_f64.w
    for deg in 0:5
        # Exact integral of ξ^deg from -1 to 1: [ξ^(deg+1)/(deg+1)]_{-1}^1
        exact_integral = (1.0^(deg + 1) - (-1.0)^(deg + 1)) / (deg + 1)
        quad_integral = sum(w .* (ξ .^ deg))
        @test quad_integral ≈ exact_integral atol = 1.0e-15
    end

    # 4. Exact differentiation for polynomials up to degree p = 3
    for deg in 0:3
        # Exact derivative of ξ^deg is deg * ξ^(deg-1)
        p_vals = ξ .^ deg
        exact_deriv = deg == 0 ? zeros(4) : deg .* (ξ .^ (deg - 1))
        num_deriv = D * p_vals
        @test num_deriv ≈ exact_deriv atol = 1.0e-14
    end

    # 5. Cross-check against SummationByPartsOperators
    # In SummationByPartsOperators, legendre_derivative_operator(xmin=-1.0, xmax=1.0, N=4)
    # uses N=4 nodes (p=3)
    sbp_op = legendre_derivative_operator(xmin = -1.0, xmax = 1.0, N = 4)
    sbp_D = Matrix(sbp_op)
    @test D ≈ sbp_D atol = 1.0e-14

    # 6. Float32 conversion check
    @test eltype(basis_f32.ξ) == Float32
    @test eltype(basis_f32.w) == Float32
    @test eltype(basis_f32.D) == Float32
    @test eltype(basis_f32.D_weak) == Float32
end
