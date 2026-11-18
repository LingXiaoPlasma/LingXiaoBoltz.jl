using Test
using LinearAlgebra
using FastGaussQuadrature
using LingXiaoDG

# ==============================================================================
# Degree-parametric GLL basis (Phase 11, Milestone 38)
# ==============================================================================

@testset "Degree-Parametric GLL Basis" begin
    for FT in (Float64, Float32), P in 2:6
        basis = gll_basis(Val(P), FT)
        p = P - 1
        tolf = FT == Float64 ? 1.0e-14 : 1.0e-6

        @test length(basis.ξ) == P
        @test basis.ξ[1] == FT(-1)
        @test basis.ξ[end] == FT(1)
        @test sum(basis.w) ≈ FT(2) atol = tolf

        M = Diagonal(Vector{FT}(basis.w))
        D = Matrix{FT}(basis.D)
        B = zeros(FT, P, P)
        B[1, 1] = -1
        B[P, P] = 1

        # SBP identity: M D + Dᵀ M = diag(-1, 0, …, 0, 1)
        @test maximum(abs.(M * D + D' * M - B)) <= (FT == Float64 ? 1.0e-13 : 1.0e-5)

        # Weak differentiation matrix
        Dw = Matrix{FT}(basis.D_weak)
        @test Dw ≈ -inv(M) * D' * M atol = (FT == Float64 ? 1.0e-13 : 1.0e-5)

        # Polynomial differentiation exact for degree ≤ p
        ξ = Vector{FT}(basis.ξ)
        for deg in 0:p
            vals = ξ .^ deg
            exact = deg == 0 ? zeros(FT, P) : deg .* (ξ .^ (deg - 1))
            @test maximum(abs.(D * vals - exact)) <= (FT == Float64 ? 1.0e-12 : 1.0e-4)
        end

        # Nodal antiderivative matrix: M_int[α, β] = ∫_{-1}^{ξ_α} ℓ_β dξ
        # Independent cross-check with high-order Gauss-Legendre quadrature.
        gl_x, gl_w = gausslegendre(30)
        for α in 2:P, β in 1:P
            a, b = -1.0, Float64(basis.ξ[α])
            s = 0.5 * (b - a) .* gl_x .+ 0.5 * (a + b)
            ℓ = ones(length(s))
            for m in 1:P
                m == β && continue
                ℓ .*= (s .- basis.ξ[m]) ./ (basis.ξ[β] - basis.ξ[m])
            end
            num = 0.5 * (b - a) * sum(gl_w .* ℓ)
            @test Float64(basis.M_int[α, β]) ≈ num atol = (FT == Float64 ? 1.0e-12 : 1.0e-5)
        end

        # First row integrates from -1 to -1, hence vanishes identically
        @test all(iszero, basis.M_int[1, :])
        # Total integral of every Lagrange basis function is its quadrature weight
        @test Vector{FT}(basis.M_int[P, :]) ≈ Vector{FT}(basis.w) atol = tolf
    end

    # Degree convention: gll_basis(p) has p + 1 nodes
    @test length(gll_basis(2).ξ) == 3
    @test length(gll_basis(5).ξ) == 6
    @test gll_basis(3).ξ == gll_basis(Val(4)).ξ

    # Backward-compatible alias is bitwise identical to GLLBasis{4}
    b4 = gll_basis4(Float64)
    bg = gll_basis(Val(4), Float64)
    @test b4 isa GLLBasis{4, Float64}
    @test b4 isa GLLBasis4{Float64}
    @test b4.ξ == bg.ξ
    @test b4.w == bg.w
    @test b4.D == bg.D
    @test b4.D_weak == bg.D_weak
    @test b4.M_int == bg.M_int

    # The historical hard-coded 4-node antiderivative matrix must be reproduced.
    # It was stored column-major and carried a ~7e-7 truncation error in one
    # entry; the recomputed matrix agrees to 1e-5 and is exact to 1e-13 against
    # the Gauss-Legendre cross-check above.
    M4_ref = [
        0.0 0.0 0.0 0.0;
        0.2206011329583298 0.3793988670416701 -0.0678153922250035 0.020601132958329815;
        0.14606553370833683 0.9011480617833333 0.4539344662916632 -0.05393446629166319;
        1/6 5/6 5/6 1/6
    ]
    @test Matrix(b4.M_int) ≈ M4_ref atol = 1.0e-5
end

@testset "Degree-Parametric 1D Poisson" begin
    for P in 2:5
        basis = gll_basis(Val(P), Float64)
        Nx = 4
        L = 1.0
        dx = L / Nx
        q = -1.0
        slope = 0.3

        n = zeros(P, Nx)
        Ex = zeros(P, Nx)
        x_nodes = zeros(P, Nx)
        for ix in 1:Nx
            for α in 1:P
                x = (ix - 1) * dx + 0.5 * dx * (basis.ξ[α] + 1)
                x_nodes[α, ix] = x
                n[α, ix] = 1.0 + slope * x
            end
        end

        solve_poisson_1d!(Ex, n, dx, basis; q = q, n0 = 1.0)

        # Manufactured solution: ∂E/∂x = q·s·(x − L/2),  ∫E dx = 0.
        # At P = 2 (linear elements) the zero-mean gauge is evaluated with
        # 2-point GLL quadrature, which is not exact for the quadratic E; the
        # resulting constant offset is O(dx²) and physically irrelevant.
        E_exact = @. q * slope * ((x_nodes - 0.5 * L)^2 / 2 - L^2 / 24)
        @test maximum(abs.(Ex - E_exact)) <= (P == 2 ? 5.0e-3 : 1.0e-12)

        # Zero net field and C⁰ continuity across element interfaces
        @test sum(basis.w[α] * 0.5 * dx * Ex[α, ix] for ix in 1:Nx, α in 1:P) ≈ 0 atol = 1.0e-12
        for ix in 1:(Nx - 1)
            @test Ex[P, ix] ≈ Ex[1, ix + 1] atol = 1.0e-12
        end
    end
end

@testset "Degree-Parametric Multidimensional Poisson" begin
    # 2D tensor-product solve with a smooth, y-independent source. Because the
    # source has no y dependence, the exact solution has E_y = 0 and the
    # tensor-product inverse must reproduce the 1D-in-x solution.
    function solve_2d(basis, P, N)
        L = 1.0
        dx = L / N
        solver = PoissonSolver2D(N, N, L, L, basis)
        rho = zeros(P, P, N, N)
        x_nodes = zeros(P, P, N, N)
        for iy in 1:N, ix in 1:N, ay in 1:P, ax in 1:P
            x = (ix - 1) * dx + 0.5 * dx * (basis.ξ[ax] + 1)
            x_nodes[ax, ay, ix, iy] = x
            rho[ax, ay, ix, iy] = sin(2π * x)
        end
        Ex = zeros(P, P, N, N)
        Ey = zeros(P, P, N, N)
        Phi = zeros(P, P, N, N)
        solve_poisson_2d!(Ex, Ey, Phi, rho, solver, basis, dx, dx)
        return Ex, Ey, x_nodes, dx
    end

    for P in 2:4
        basis = gll_basis(Val(P), Float64)
        Ex4, Ey4, x4, dx4 = solve_2d(basis, P, 4)
        Ex8, Ey8, x8, dx8 = solve_2d(basis, P, 8)

        E_exact(x) = -cos(2π * x) / (2π)
        err4 = maximum(abs.(Ex4 .- E_exact.(x4)))
        err8 = maximum(abs.(Ex8 .- E_exact.(x8)))

        # The discrete solution must converge under refinement for every P.
        @test err8 < err4 / 1.5
        @test isfinite(err8)
        # A y-independent source must not generate a y electric field.
        @test maximum(abs.(Ey4)) <= 1.0e-10
        @test maximum(abs.(Ey8)) <= 1.0e-10
    end

    # 3D tensor-product path: a source depending only on x must reproduce the
    # 2D x-solution and produce exactly zero y/z fields.
    basis = gll_basis(Val(3), Float64)
    N = 4
    dx = 1.0 / N
    solver3 = PoissonSolver3D(N, N, N, 1.0, 1.0, 1.0, basis)
    rho3 = zeros(3, 3, 3, N, N, N)
    for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:3, ay in 1:3, ax in 1:3
        x = (ix - 1) * dx + 0.5 * dx * (basis.ξ[ax] + 1)
        rho3[ax, ay, az, ix, iy, iz] = sin(2π * x)
    end
    Ex3 = zeros(3, 3, 3, N, N, N)
    Ey3 = zeros(3, 3, 3, N, N, N)
    Ez3 = zeros(3, 3, 3, N, N, N)
    Phi3 = zeros(3, 3, 3, N, N, N)
    solve_poisson_3d!(Ex3, Ey3, Ez3, Phi3, rho3, solver3, basis, dx, dx, dx)
    @test maximum(abs.(Ey3)) <= 1.0e-10
    @test maximum(abs.(Ez3)) <= 1.0e-10
    @test maximum(abs.(Ex3)) > 0
    @test all(isfinite, Ex3)
end
