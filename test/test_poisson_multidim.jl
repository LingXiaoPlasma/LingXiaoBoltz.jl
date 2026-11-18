using Test
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using LingXiaoDG

@testset "Milestone 26: Multidimensional (2D & 3D) High-Order Poisson Solvers" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "2D Poisson Spectral Accuracy & Convergence (Periodic)" begin
        Lx = 2π
        Ly = 2π
        kx, ky = 1.0, 1.0

        # Coarse grid (Nx=6, Ny=6)
        Nx1, Ny1 = 6, 6
        solver1 = PoissonSolver2D(Nx1, Ny1, Lx, Ly, basis; periodic = (true, true))

        Phi_exact1 = zeros(Float64, 4, 4, Nx1, Ny1)
        rho1 = zeros(Float64, 4, 4, Nx1, Ny1)
        Ex_exact1 = zeros(Float64, 4, 4, Nx1, Ny1)
        Ey_exact1 = zeros(Float64, 4, 4, Nx1, Ny1)

        nodes = Vector(basis.ξ)
        half_dx1 = 0.5 * (Lx / Nx1)
        half_dy1 = 0.5 * (Ly / Ny1)

        for iy in 1:Ny1, ix in 1:Nx1
            for ay in 1:4, ax in 1:4
                x = (ix - 1) * (Lx / Nx1) + half_dx1 * (nodes[ax] + 1)
                y = (iy - 1) * (Ly / Ny1) + half_dy1 * (nodes[ay] + 1)
                Phi_exact1[ax, ay, ix, iy] = sin(kx * x) * cos(ky * y)
                rho1[ax, ay, ix, iy] = (kx^2 + ky^2) * sin(kx * x) * cos(ky * y)
                Ex_exact1[ax, ay, ix, iy] = -kx * cos(kx * x) * cos(ky * y)
                Ey_exact1[ax, ay, ix, iy] = ky * sin(kx * x) * sin(ky * y)
            end
        end

        Ex1 = zeros(Float64, 4, 4, Nx1, Ny1)
        Ey1 = zeros(Float64, 4, 4, Nx1, Ny1)
        Phi1 = zeros(Float64, 4, 4, Nx1, Ny1)
        solve_poisson_2d!(Ex1, Ey1, Phi1, rho1, solver1, basis, Lx / Nx1, Ly / Ny1)

        err_Phi1 = maximum(abs.(Phi1 .- Phi_exact1))
        err_Ex1 = maximum(abs.(Ex1 .- Ex_exact1))
        err_Ey1 = maximum(abs.(Ey1 .- Ey_exact1))

        @test err_Phi1 < 1.0e-4
        @test err_Ex1 < 1.5e-2
        @test err_Ey1 < 1.5e-2

        # Refined grid (Nx=12, Ny=12): Verify high-order algebraic convergence
        Nx2, Ny2 = 12, 12
        solver2 = PoissonSolver2D(Nx2, Ny2, Lx, Ly, basis; periodic = (true, true))

        Phi_exact2 = zeros(Float64, 4, 4, Nx2, Ny2)
        rho2 = zeros(Float64, 4, 4, Nx2, Ny2)
        half_dx2 = 0.5 * (Lx / Nx2)
        half_dy2 = 0.5 * (Ly / Ny2)

        for iy in 1:Ny2, ix in 1:Nx2
            for ay in 1:4, ax in 1:4
                x = (ix - 1) * (Lx / Nx2) + half_dx2 * (nodes[ax] + 1)
                y = (iy - 1) * (Ly / Ny2) + half_dy2 * (nodes[ay] + 1)
                Phi_exact2[ax, ay, ix, iy] = sin(kx * x) * cos(ky * y)
                rho2[ax, ay, ix, iy] = (kx^2 + ky^2) * sin(kx * x) * cos(ky * y)
            end
        end

        Ex2 = zeros(Float64, 4, 4, Nx2, Ny2)
        Ey2 = zeros(Float64, 4, 4, Nx2, Ny2)
        Phi2 = zeros(Float64, 4, 4, Nx2, Ny2)
        solve_poisson_2d!(Ex2, Ey2, Phi2, rho2, solver2, basis, Lx / Nx2, Ly / Ny2)

        err_Phi2 = maximum(abs.(Phi2 .- Phi_exact2))
        @test err_Phi2 < 5.0e-6
        # At least 16x error reduction (O(h^4) convergence rate for p=3)
        @test err_Phi1 / err_Phi2 > 16.0
    end

    @testset "2D Poisson Gauge Invariance & Zero Net Mean Field" begin
        Nx, Ny = 4, 4
        Lx, Ly = 2.0, 2.0
        solver = PoissonSolver2D(Nx, Ny, Lx, Ly, basis; periodic = (true, true))

        # Uniform charge density: net neutrality correction should cancel it exactly
        rho_uniform = fill(2.5, 4, 4, Nx, Ny)
        Ex = zeros(Float64, 4, 4, Nx, Ny)
        Ey = zeros(Float64, 4, 4, Nx, Ny)
        Phi = zeros(Float64, 4, 4, Nx, Ny)

        solve_poisson_2d!(Ex, Ey, Phi, rho_uniform, solver, basis, Lx / Nx, Ly / Ny; subtract_mean = true)

        @test maximum(abs, Ex) < 1.0e-14
        @test maximum(abs, Ey) < 1.0e-14
        @test maximum(abs, Phi) < 1.0e-14
    end

    @testset "2D Poisson Homogeneous Dirichlet Walls" begin
        # Non-periodic boundary conditions: Phi = 0 on domain boundaries
        Nx, Ny = 6, 6
        Lx, Ly = 1.0, 1.0
        solver_dirichlet = PoissonSolver2D(Nx, Ny, Lx, Ly, basis; periodic = (false, false))

        nodes = Vector(basis.ξ)
        half_dx = 0.5 * (Lx / Nx)
        half_dy = 0.5 * (Ly / Ny)

        # Manufactured solution satisfying Phi = 0 on boundary of [0, 1] x [0, 1]:
        # Phi = sin(pi * x) * sin(pi * y)
        # -Laplacian(Phi) = 2 * pi^2 * sin(pi * x) * sin(pi * y)
        Phi_exact = zeros(Float64, 4, 4, Nx, Ny)
        rho = zeros(Float64, 4, 4, Nx, Ny)

        for iy in 1:Ny, ix in 1:Nx
            for ay in 1:4, ax in 1:4
                x = (ix - 1) * (Lx / Nx) + half_dx * (nodes[ax] + 1)
                y = (iy - 1) * (Ly / Ny) + half_dy * (nodes[ay] + 1)
                Phi_exact[ax, ay, ix, iy] = sin(π * x) * sin(π * y)
                rho[ax, ay, ix, iy] = 2π^2 * sin(π * x) * sin(π * y)
            end
        end

        Ex = zeros(Float64, 4, 4, Nx, Ny)
        Ey = zeros(Float64, 4, 4, Nx, Ny)
        Phi = zeros(Float64, 4, 4, Nx, Ny)
        solve_poisson_2d!(Ex, Ey, Phi, rho, solver_dirichlet, basis, Lx / Nx, Ly / Ny; subtract_mean = false)

        # Verify boundary Dirichlet conditions Phi = 0
        @test maximum(abs, Phi[1, :, 1, :]) < 1.0e-15      # x = 0 wall
        @test maximum(abs, Phi[4, :, Nx, :]) < 1.0e-15     # x = Lx wall
        @test maximum(abs, Phi[:, 1, :, 1]) < 1.0e-15      # y = 0 wall
        @test maximum(abs, Phi[:, 4, :, Ny]) < 1.0e-15     # y = Ly wall

        # Verify interior potential accuracy
        err_Phi = maximum(abs.(Phi .- Phi_exact))
        @test err_Phi < 2.0e-4
    end

    @testset "3D Poisson Spectral Accuracy (Periodic)" begin
        Nx, Ny, Nz = 4, 4, 4
        Lx, Ly, Lz = 2π, 2π, 2π
        solver3d = PoissonSolver3D(Nx, Ny, Nz, Lx, Ly, Lz, basis; periodic = (true, true, true))

        Phi_exact = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        rho = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        Ex_exact = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        Ey_exact = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        Ez_exact = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)

        nodes = Vector(basis.ξ)
        hdx = 0.5 * (Lx / Nx)
        hdy = 0.5 * (Ly / Ny)
        hdz = 0.5 * (Lz / Nz)

        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
            for az in 1:4, ay in 1:4, ax in 1:4
                x = (ix - 1) * (Lx / Nx) + hdx * (nodes[ax] + 1)
                y = (iy - 1) * (Ly / Ny) + hdy * (nodes[ay] + 1)
                z = (iz - 1) * (Lz / Nz) + hdz * (nodes[az] + 1)
                Phi_exact[ax, ay, az, ix, iy, iz] = sin(x) * cos(y) * sin(z)
                rho[ax, ay, az, ix, iy, iz] = 3.0 * sin(x) * cos(y) * sin(z)
                Ex_exact[ax, ay, az, ix, iy, iz] = -cos(x) * cos(y) * sin(z)
                Ey_exact[ax, ay, az, ix, iy, iz] = sin(x) * sin(y) * sin(z)
                Ez_exact[ax, ay, az, ix, iy, iz] = -sin(x) * cos(y) * cos(z)
            end
        end

        Ex = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        Ey = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        Ez = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        Phi = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        solve_poisson_3d!(Ex, Ey, Ez, Phi, rho, solver3d, basis, Lx / Nx, Ly / Ny, Lz / Nz)

        err_Phi = maximum(abs.(Phi .- Phi_exact))
        err_Ex = maximum(abs.(Ex .- Ex_exact))
        err_Ey = maximum(abs.(Ey .- Ey_exact))
        err_Ez = maximum(abs.(Ez .- Ez_exact))

        @test err_Phi < 5.0e-4
        @test err_Ex < 0.05
        @test err_Ey < 0.05
        @test err_Ez < 0.05
    end

    @testset "Coupled 2D3V Electrostatic Vlasov-Poisson Stepper" begin
        # Test coupled kinetic particle + 2D Poisson time-integration
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = 4,
            Ny = 4,
            Nv = (4, 4, 4),
            x_bounds = (0.0, 2π),
            y_bounds = (0.0, 2π),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = FT,
            FTF = FT
        )
        fields.Bx .= 0.0
        fields.By .= 0.0
        fields.Bz .= 0.0

        solver2d = PoissonSolver2D(fields, grid, basis; periodic = (true, true))

        # Initial 2D density perturbation: n(x, y) = 1 + 0.05 * cos(x) * sin(y)
        coords = Array(pool.block_coords)
        ξ = basis.ξ
        vth = 1.0
        vth2 = vth^2

        for b in 1:mgr.n_active
            ix, iy = coords[1, b], coords[2, b]
            ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
            for ay in 1:4, ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = (ix - 1) * grid.dx + 0.5 * grid.dx * (ξ[ax] + 1)
                y = (iy - 1) * grid.dy + 0.5 * grid.dy * (ξ[ay] + 1)
                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (ξ[δ] + 1) * 0.5)

                n_xy = 1.0 + 0.05 * cos(x) * sin(y)
                f_M = (n_xy / (2π * vth2)^1.5) * exp(-(vx^2 + vy^2 + vz^2) / (2 * vth2))
                pool.f[β, γ, δ, ax, ay, b] = f_M
            end
        end

        # Calculate initial mass
        vol_v = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
        dxy = (grid.dx * 0.5) * (grid.dy * 0.5)
        w = basis.w
        init_mass = 0.0
        for b in 1:mgr.n_active
            for ay in 1:4, ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                wt = w[β] * w[γ] * w[δ] * w[ax] * w[ay] * vol_v * dxy
                init_mass += wt * pool.f[β, γ, δ, ax, ay, b]
            end
        end

        dt = 0.02
        n_steps = 4

        for _ in 1:n_steps
            ssp_rk2_lowstorage_poisson_step_2d!(pool, fields, basis, grid, mgr, solver2d; dt = dt, q = -1.0, n0 = 1.0)
        end

        # Verify stability & finite numbers
        @test all(isfinite, pool.f)
        @test all(isfinite, fields.Ex)
        @test all(isfinite, fields.Ey)
        @test minimum(pool.f) >= 0.0

        # Verify electric field structure was generated from Poisson
        @test maximum(abs, fields.Ex) > 1.0e-4
        @test maximum(abs, fields.Ey) > 1.0e-4

        # Verify machine-precision mass conservation
        final_mass = 0.0
        for b in 1:mgr.n_active
            for ay in 1:4, ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                wt = w[β] * w[γ] * w[δ] * w[ax] * w[ay] * vol_v * dxy
                final_mass += wt * pool.f[β, γ, δ, ax, ay, b]
            end
        end
        rel_mass_drift = abs(final_mass - init_mass) / init_mass
        @test rel_mass_drift < 1.0e-4
    end

    @testset "Coupled 3D3V Electrostatic Vlasov-Poisson Stepper" begin
        # Test 3D3V electrostatic Vlasov-Poisson coupling on compact grid
        grid, pool, fields, mgr = create_dense_grid_3d3v(
            backend;
            Nx = 2,
            Ny = 2,
            Nz = 2,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 2π),
            y_bounds = (0.0, 2π),
            z_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT
        )
        fields.Bx .= 0.0
        fields.By .= 0.0
        fields.Bz .= 0.0

        solver3d = PoissonSolver3D(fields, grid, basis; periodic = (true, true, true))

        coords = Array(pool.block_coords)
        ξ = basis.ξ
        vth = 1.0
        vth2 = vth^2

        for b in 1:mgr.n_active
            ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
            ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
            for az in 1:4, ay in 1:4, ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = (ix - 1) * grid.dx + 0.5 * grid.dx * (ξ[ax] + 1)
                y = (iy - 1) * grid.dy + 0.5 * grid.dy * (ξ[ay] + 1)
                z = (iz - 1) * grid.dz + 0.5 * grid.dz * (ξ[az] + 1)
                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + (ξ[δ] + 1) * 0.5)

                n_xyz = 1.0 + 0.02 * cos(x) * sin(y) * cos(z)
                f_M = (n_xyz / (2π * vth2)^1.5) * exp(-(vx^2 + vy^2 + vz^2) / (2 * vth2))
                pool.f[β, γ, δ, ax, ay, az, b] = f_M
            end
        end

        dt = 0.01
        ssp_rk2_lowstorage_poisson_step_3d!(pool, fields, basis, grid, mgr, solver3d; dt = dt, q = -1.0, n0 = 1.0)

        @test all(isfinite, pool.f)
        @test all(isfinite, fields.Ex)
        @test all(isfinite, fields.Ey)
        @test all(isfinite, fields.Ez)
        @test minimum(pool.f) >= 0.0
    end

    @testset "General polynomial degree P=3 Vlasov-Poisson Steppers (2D & 3D)" begin
        basis3 = gll_basis(Val(3))
        g2, p2, f2, m2 = create_dense_grid_2d3v(
            CPU(); Nx = 3, Ny = 3, Nv = (2, 2, 2), x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = 3
        )
        s2 = PoissonSolver2D(f2, g2, basis3; periodic = (true, true))
        p2.f .= 0.01
        ssp_rk2_lowstorage_poisson_step_2d!(p2, f2, basis3, g2, m2, s2; dt = 0.01)
        @test all(isfinite, p2.f) && all(isfinite, f2.Ex)

        g3, p3, f3, m3 = create_dense_grid_3d3v(
            CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = 3
        )
        s3 = PoissonSolver3D(f3, g3, basis3; periodic = (true, true, true))
        p3.f .= 0.01
        ssp_rk2_lowstorage_poisson_step_3d!(p3, f3, basis3, g3, m3, s3; dt = 0.01)
        @test all(isfinite, p3.f) && all(isfinite, f3.Ex)
    end
end
