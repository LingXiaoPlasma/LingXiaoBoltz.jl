using Test
using VlasovDG
using LinearAlgebra

# ==============================================================================
# h/p convergence verification (Phase 11, Milestone 40)
#
# Every case fits the observed order from three refinement levels and asserts
# it. A regression in the discretization fails the test instead of merely
# printing a larger error.
# ==============================================================================

"""
    fit_order(hs, errs)

Least-squares slope of log(error) versus log(h).
"""
function fit_order(hs, errs)
    x = log.(hs)
    y = log.(errs)
    xm, ym = sum(x) / length(x), sum(y) / length(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

function nodes_1d(P, N, L)
    x = zeros(P, N)
    for ix in 1:N, α in 1:P
        x[α, ix] = (ix - 1) * (L / N) + 0.5 * (L / N) * (gll_basis(Val(P)).ξ[α] + 1)
    end
    return x
end

@testset "h/p Convergence" begin
    L = 1.0

    @testset "1D DG spatial derivative (p = $(P - 1))" for P in (3, 4, 5)
        basis = gll_basis(Val(P), Float64)
        hs, errs = Float64[], Float64[]
        for N in (4, 8, 16)
            dx = L / N
            U = zeros(P, N)
            x = nodes_1d(P, N, L)
            U .= sin.(2π .* x)
            dU = similar(U)
            spatial_derivative_gll!(dU, U, basis, 1 / dx; periodic = true)

            exact = 2π .* cos.(2π .* x)
            err2 = 0.0
            for ix in 1:N, α in 1:P
                err2 += basis.w[α] * 0.5 * dx * (dU[α, ix] - exact[α, ix])^2
            end
            push!(hs, dx)
            push!(errs, sqrt(err2))
        end
        slope = fit_order(hs, errs)
        @info "1D derivative" P p = P - 1 errors = errs slope
        # The DG first-derivative operator converges at order p at the GLL nodes
        @test slope >= (P - 1) - 0.2
    end

    @testset "2D DG x-derivative (p = $(P - 1))" for P in (3, 4, 5)
        basis = gll_basis(Val(P), Float64)
        hs, errs = Float64[], Float64[]
        for N in (4, 8, 16)
            dx = L / N
            U = zeros(P, P, N, N)
            exact = zeros(P, P, N, N)
            for iy in 1:N, ix in 1:N, ay in 1:P, ax in 1:P
                x = (ix - 1) * dx + 0.5 * dx * (basis.ξ[ax] + 1)
                U[ax, ay, ix, iy] = sin(2π * x)
                exact[ax, ay, ix, iy] = 2π * cos(2π * x)
            end
            dU = similar(U)
            spatial_derivative_gll_2d_x!(dU, U, basis, 1 / dx; periodic = true)

            err2 = 0.0
            for iy in 1:N, ix in 1:N, ay in 1:P, ax in 1:P
                err2 += basis.w[ax] * basis.w[ay] * 0.25 * dx * dx *
                    (dU[ax, ay, ix, iy] - exact[ax, ay, ix, iy])^2
            end
            push!(hs, dx)
            push!(errs, sqrt(err2))
        end
        slope = fit_order(hs, errs)
        @info "2D derivative" P p = P - 1 errors = errs slope
        @test slope >= (P - 1) - 0.2
    end

    @testset "1D Poisson (p = $(P - 1))" for P in (3, 4, 5)
        basis = gll_basis(Val(P), Float64)
        hs, errs = Float64[], Float64[]
        for N in (8, 16, 32)
            dx = L / N
            x = nodes_1d(P, N, L)
            n = @. 1.0 - sin(2π * x)   # q = -1  ⇒  ρ = sin(2πx)
            Ex = zeros(P, N)
            solve_poisson_1d!(Ex, n, dx, basis; q = -1.0, n0 = 1.0)

            exact = @. -cos(2π * x) / (2π)
            err2 = 0.0
            for ix in 1:N, α in 1:P
                err2 += basis.w[α] * 0.5 * dx * (Ex[α, ix] - exact[α, ix])^2
            end
            push!(hs, dx)
            push!(errs, sqrt(err2))
        end
        slope = fit_order(hs, errs)
        @info "1D Poisson" P p = P - 1 errors = errs slope
        # Exact nodal antiderivative integration superconverges at order p + 2
        @test slope >= (P - 1) + 1.5
    end

    @testset "2D Poisson (p = $(P - 1))" for P in (3, 4, 5)
        basis = gll_basis(Val(P), Float64)
        hs, errs = Float64[], Float64[]
        for N in (4, 8, 16)
            dx = L / N
            solver = PoissonSolver2D(N, N, L, L, basis)
            rho = zeros(P, P, N, N)
            x = zeros(P, P, N, N)
            for iy in 1:N, ix in 1:N, ay in 1:P, ax in 1:P
                xx = (ix - 1) * dx + 0.5 * dx * (basis.ξ[ax] + 1)
                x[ax, ay, ix, iy] = xx
                rho[ax, ay, ix, iy] = sin(2π * xx)
            end
            Ex = zeros(P, P, N, N)
            Ey = zeros(P, P, N, N)
            Phi = zeros(P, P, N, N)
            solve_poisson_2d!(Ex, Ey, Phi, rho, solver, basis, dx, dx)

            exact = @. -cos(2π * x) / (2π)
            err2 = 0.0
            for iy in 1:N, ix in 1:N, ay in 1:P, ax in 1:P
                err2 += basis.w[ax] * basis.w[ay] * 0.25 * dx * dx *
                    (Ex[ax, ay, ix, iy] - exact[ax, ay, ix, iy])^2
            end
            push!(hs, dx)
            push!(errs, sqrt(err2))
        end
        slope = fit_order(hs, errs)
        @info "2D Poisson" P p = P - 1 errors = errs slope
        # E is the gradient of the degree-p potential, hence order p
        @test slope >= (P - 1) - 0.2
    end

    # The velocity-space collision operator is still a four-node specialization
    # (see plans/PHASE11_PLAN.md §10); its convergence is covered at fixed
    # degree by test_collisions.jl and will join this table once it accepts P.
end
