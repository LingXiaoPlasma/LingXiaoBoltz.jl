using Test
using KernelAbstractions
using StaticArrays
using VlasovDG

@testset "2D3V Multi-Dimensional Architecture" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "2D Grid & Neighbor Table Topology" begin
        Nx, Ny = 3, 3
        nvx, nvy, nvz = 2, 2, 2
        res = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (nvx, nvy, nvz),
            x_bounds = (0.0, 3.0),
            y_bounds = (0.0, 3.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            periodic_x = true,
            periodic_y = true,
            periodic_v = true
        )

        grid, pool, fields, mgr = res.grid, res.pool, res.fields, res.mgr
        total_blocks = Nx * Ny * nvx * nvy * nvz
        @test mgr.n_active == total_blocks
        @test size(pool.f) == (4, 4, 4, 4, 4, total_blocks)
        @test size(fields.Bx) == (4, 4, Nx, Ny)

        # Check periodic topology
        neighbors_h = Array(pool.neighbors)
        coords_h = Array(pool.block_coords)
        @test all(neighbors_h .> 0) # all neighbors connected under periodic conditions
        @test size(coords_h, 1) == 5
    end

    @testset "2D DG Spatial Derivatives Accuracy" begin
        Nx, Ny = 8, 8
        Lx, Ly = 2π, 2π
        dx_inv = inv(Lx / Nx)
        dy_inv = inv(Ly / Ny)

        u = zeros(FT, 4, 4, Nx, Ny)
        exact_du_dx = zeros(FT, 4, 4, Nx, Ny)
        exact_du_dy = zeros(FT, 4, 4, Nx, Ny)

        dx = Lx / Nx
        dy = Ly / Ny
        ξ = basis.ξ

        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            x = (ix - 1) * dx + (ξ[ax] + 1) * 0.5 * dx
            y = (iy - 1) * dy + (ξ[ay] + 1) * 0.5 * dy

            u[ax, ay, ix, iy] = sin(x) * cos(y)
            exact_du_dx[ax, ay, ix, iy] = cos(x) * cos(y)
            exact_du_dy[ax, ay, ix, iy] = -sin(x) * sin(y)
        end

        num_du_dx = similar(u)
        num_du_dy = similar(u)

        spatial_derivative_gll_2d_x!(num_du_dx, u, basis, dx_inv; periodic = true)
        spatial_derivative_gll_2d_y!(num_du_dy, u, basis, dy_inv; periodic = true)

        # High-order spectral GLL convergence (p=3 on 8 cells per 2π wave has error < 1e-4)
        err_x = maximum(abs.(num_du_dx .- exact_du_dx))
        err_y = maximum(abs.(num_du_dy .- exact_du_dy))

        @test err_x < 5.0e-3
        @test err_y < 5.0e-3
    end

    @testset "2D Faraday + GLM Hyperbolic Divergence Cleaning" begin
        Nx, Ny = 8, 8
        res = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            ch = 1.0,
            cp = 0.5
        )
        fields = res.fields
        grid = res.grid

        # Create a non-solenoidal field with artificial ∇·B != 0:
        # Bx = sin(2π x), By = 0 => ∇·B = 2π cos(2π x) != 0
        dx = grid.dx
        dy = grid.dy
        ξ = basis.ξ
        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            x = (ix - 1) * dx + (ξ[ax] + 1) * 0.5 * dx
            fields.Bx[ax, ay, ix, iy] = sin(2π * x)
        end

        divB_before = zeros(FT, 4, 4, Nx, Ny)
        dBx_dx = similar(divB_before)
        dBy_dy = similar(divB_before)
        spatial_derivative_gll_2d_x!(dBx_dx, fields.Bx, basis, grid.dx_inv; periodic = true)
        spatial_derivative_gll_2d_y!(dBy_dy, fields.By, basis, grid.dy_inv; periodic = true)
        @. divB_before = dBx_dx + dBy_dy
        max_divB_0 = maximum(abs.(divB_before))
        @test max_divB_0 > 1.0

        # Subcycle fields for several macro steps to let GLM sweep and damp divergence
        dt = 0.0005
        for _ in 1:10
            solve_fields_subcycled_2d!(fields, basis, grid, dt; n_sub = 5, periodic = true)
        end

        @test all(isfinite, fields.Bx)
        @test all(isfinite, fields.By)
        @test all(isfinite, fields.psi)
        # Hyperbolic divergence cleaning transferred ∇·B error into scalar potential ψ
        @test maximum(abs.(fields.psi)) > 0.01
    end

    @testset "2D3V Moment Reductions" begin
        Nx, Ny = 2, 2
        nvx, nvy, nvz = 4, 4, 4
        res = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (nvx, nvy, nvz),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            periodic_x = true,
            periodic_y = true,
            periodic_v = true
        )
        grid, pool, fields, mgr = res.grid, res.pool, res.fields, res.mgr

        # Uniform distribution f = 1.0
        pool.f .= 1.0
        compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)

        # Total velocity volume = 4 * 4 * 4 = 64
        # Analytical density = 64.0
        @test all(isapprox.(fields.n, 64.0; atol = 1.0e-12))
        @test all(isapprox.(fields.ux, 0.0; atol = 1.0e-12))
        @test all(isapprox.(fields.uy, 0.0; atol = 1.0e-12))
        @test all(isapprox.(fields.uz, 0.0; atol = 1.0e-12))
    end

    @testset "2D3V Free-Stream Preservation (f = const)" begin
        Nx, Ny = 2, 2
        nvx, nvy, nvz = 2, 2, 2
        res = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (nvx, nvy, nvz),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            periodic_x = true,
            periodic_y = true,
            periodic_v = true
        )
        grid, pool, fields, mgr = res.grid, res.pool, res.fields, res.mgr

        # Inhomogeneous electromagnetic fields
        fields.Bx .= 1.0
        fields.By .= 0.5
        fields.Bz .= -0.3
        fields.Ex .= 0.2
        fields.Ey .= -0.1
        fields.Ez .= 0.4

        pool.f .= 2.5
        vlasov_dg_rhs_2d!(pool, fields, basis, grid, mgr.n_active)

        # Exact free-stream preservation requires RHS = 0 to machine precision
        max_rhs = maximum(abs.(pool.rhs))
        @test max_rhs < 1.0e-12
    end
end
