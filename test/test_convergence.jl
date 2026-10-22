using Test
using VlasovDG
using LinearAlgebra
using KernelAbstractions
using StaticArrays: SVector

function _poisson_grid_3d(N, P)
    h = 1.0 / N
    v0, dv = SVector(-1.0, -1.0, -1.0), SVector(1.0, 1.0, 1.0)
    grid = PhaseGrid3D3V{Float64}(0.0, h, 1 / h, 0.0, h, 1 / h, 0.0, h, 1 / h, v0, dv, 1 ./ dv, 1.0, 1.0, 0.1)
    return grid, allocate_fields_3d(CPU(), N, N, N; FTF = Float64, P = P)
end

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

    @testset "3D DG x-derivative (p = $(P - 1))" for P in (3, 4, 5)
        basis = gll_basis(Val(P), Float64)
        hs, errs = Float64[], Float64[]
        for N in (3, 6, 12)
            dx = L / N
            U = zeros(P, P, P, N, N, N)
            dU = similar(U)
            for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:P, ay in 1:P, ax in 1:P
                x = (ix - 1) * dx + 0.5 * dx * (basis.ξ[ax] + 1)
                U[ax, ay, az, ix, iy, iz] = sin(2π * x)
            end
            spatial_derivative_gll_3d_x!(dU, U, basis, 1 / dx; periodic = true)

            err2 = 0.0
            for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:P, ay in 1:P, ax in 1:P
                x = (ix - 1) * dx + 0.5 * dx * (basis.ξ[ax] + 1)
                w = basis.w[ax] * basis.w[ay] * basis.w[az] * (0.5 * dx)^3
                err2 += w * (dU[ax, ay, az, ix, iy, iz] - 2π * cos(2π * x))^2
            end
            push!(hs, dx)
            push!(errs, sqrt(err2))
        end
        slope = fit_order(hs, errs)
        @info "3D derivative" P p = P - 1 errors = errs slope
        @test slope >= (P - 1) - 0.2
    end

    # 3D3V Vlasov spatial operator: a manufactured free-streaming state
    #   f0 = M(v) (1 + a cos(k x)),  M = exp(-|v|²/(2T))
    # has the exact RHS  -v·∇f0 = a k vx sin(k x) M(v).  Comparing the DG RHS
    # against it measures the full 3D operator (velocity volume term, three
    # spatial fluxes, upwind face states) without any time-integration error.
    @testset "3D3V Vlasov RHS (p = $(P - 1))" for P in (3, 4, 5)
        basis = gll_basis(Val(P), Float64)
        a, k, T = 0.2, 2π, 0.5
        hs, errs = Float64[], Float64[]
        for N in (3, 6, 12)
            grid, pool, fields, mgr = create_dense_grid_3d3v(
                CPU(); Nx = N, Ny = 2, Nz = 2, Nv = (2, 2, 2),
                x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
                v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
                FT = Float64, FTF = Float64, P = P
            )
            coords = Array(pool.block_coords)
            ν = basis.ξ
            fval(vx, vy, vz, x) = exp(-(vx^2 + vy^2 + vz^2) / (2T)) * (1 + a * cos(k * x))
            for b in 1:mgr.n_active, az in 1:P, ay in 1:P, ax in 1:P
                x = grid.xmin + (coords[1, b] - 1) * grid.dx + 0.5 * grid.dx * (ν[ax] + 1)
                for δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * ((coords[4, b] - 1) + 0.5 * (ν[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * ((coords[5, b] - 1) + 0.5 * (ν[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * ((coords[6, b] - 1) + 0.5 * (ν[δ] + 1))
                    pool.f[β, γ, δ, ax, ay, az, b] = fval(vx, vy, vz, x)
                end
            end

            vlasov_dg_rhs_3d!(pool, fields, basis, grid, mgr.n_active)

            num, den, dx = 0.0, 0.0, Float64(grid.dx)
            wv = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
            for b in 1:mgr.n_active, az in 1:P, ay in 1:P, ax in 1:P
                x = grid.xmin + (coords[1, b] - 1) * dx + 0.5 * dx * (ν[ax] + 1)
                for δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * ((coords[4, b] - 1) + 0.5 * (ν[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * ((coords[5, b] - 1) + 0.5 * (ν[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * ((coords[6, b] - 1) + 0.5 * (ν[δ] + 1))
                    w = basis.w[β] * basis.w[γ] * basis.w[δ] * wv *
                        basis.w[ax] * basis.w[ay] * basis.w[az] * (0.5 * dx)^3
                    exact = a * k * vx * sin(k * x) * exp(-(vx^2 + vy^2 + vz^2) / (2T))
                    num += w * (pool.rhs[β, γ, δ, ax, ay, az, b] - exact)^2
                    den += w * exact^2
                end
            end
            push!(hs, dx)
            push!(errs, sqrt(num / den))
        end
        slope = fit_order(hs, errs)
        @info "3D Vlasov RHS" P p = P - 1 errors = errs slope
        @test slope >= (P - 1) - 0.2
    end

    # 3D Poisson: n = 1 - sin(2πx) (uniform in y, z), q = -1, n0 = 1, so
    # ∇²φ = sin(2πx) and the exact field is Ex = -cos(2πx)/(2π), Ey = Ez = 0.
    @testset "3D Poisson (p = $(P - 1))" for P in (3, 4, 5)
        basis = gll_basis(Val(P), Float64)
        hs, errs = Float64[], Float64[]
        for N in (4, 8, 16)
            # Only the spatial grid and the fields are needed.  `create_dense_grid_3d3v`
            # would also allocate the 6D distribution: ~4 GB per register at N = 16,
            # P = 5, enough to exhaust a 16 GB machine.
            grid, fields = _poisson_grid_3d(N, P)
            ν = basis.ξ
            dx = Float64(grid.dx)
            for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:P, ay in 1:P, ax in 1:P
                x = (ix - 1) * dx + 0.5 * dx * (ν[ax] + 1)
                fields.n[ax, ay, az, ix, iy, iz] = 1.0 - sin(2π * x)
            end

            solver = PoissonSolver3D(fields, grid, basis)
            solve_poisson_3d!(fields, solver, basis, grid; q = -1.0, n0 = 1.0)

            num, den = 0.0, 0.0
            for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:P, ay in 1:P, ax in 1:P
                x = (ix - 1) * dx + 0.5 * dx * (ν[ax] + 1)
                w = basis.w[ax] * basis.w[ay] * basis.w[az] * (0.5 * dx)^3
                ex = -cos(2π * x) / (2π)
                num += w * (fields.Ex[ax, ay, az, ix, iy, iz] - ex)^2
                den += w * ex^2
            end
            push!(hs, dx)
            push!(errs, sqrt(num / den))
        end
        slope = fit_order(hs, errs)
        @info "3D Poisson" P p = P - 1 errors = errs slope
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
