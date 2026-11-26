# test/test_conducting_boundaries.jl
# Conducting inner and outer boundary conditions on immersed Cartesian grids

using Test
using StaticArrays
using KernelAbstractions
using LinearAlgebra
using LingXiaoBoltz

@testset "Conducting Inner Boundary Conditions" begin
    backend = CPU()
    basis = gll_basis4(Float64)

    @testset "1. Mollifier Geometry & C1 Smoothness" begin
        # Test the interior mollifier formula:
        # chi(r) = 1 for r <= R - delta
        # chi(r) = 0.5 * (1 + cos(pi * (r - (R - delta)) / delta)) for R - delta < r < R
        # chi(r) = 0 for r >= R
        R = 2.0
        delta = 0.8
        mollifier = r -> begin
            if r <= R - delta
                1.0
            elseif r < R
                s = (r - (R - delta)) / delta
                0.5 * (1.0 + cos(pi * s))
            else
                0.0
            end
        end

        # Core value
        @test mollifier(0.0) == 1.0
        @test mollifier(R - delta) == 1.0
        @test mollifier(R - 0.5 * delta) ≈ 0.5

        # Surface value
        @test mollifier(R) == 0.0
        @test mollifier(R + 0.1) == 0.0

        # Derivative continuity across boundary r = R
        eps_dr = 1.0e-6
        dchi_dr_surface = (mollifier(R) - mollifier(R - eps_dr)) / eps_dr
        @test abs(dchi_dr_surface) < 1.0e-4 # Derivative vanishes at physical surface

        # Derivative continuity across core transition r = R - delta
        dchi_dr_core = (mollifier(R - delta + eps_dr) - mollifier(R - delta)) / eps_dr
        @test abs(dchi_dr_core) < 1.0e-4 # Derivative vanishes at core transition
    end

    @testset "2. 2D Conducting Boundary & Volume Penalization" begin
        res2d = create_dense_grid_2d3v(backend; Nx = 8, Ny = 8, Nv = (4, 4, 4), x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0))
        fields = res2d.fields
        grid = res2d.grid

        # Initialize uniform fields
        fields.Bx .= 1.0
        fields.By .= 2.0
        fields.Bz .= 3.0
        fields.Ex .= 4.0
        fields.Ey .= 5.0
        fields.Ez .= 6.0
        fields.psi .= 0.5

        obs = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.5, field_bc = :conducting, penalization_rate = 0.1)
        apply_obstacle_fields_2d!(fields, obs, grid, basis)

        dx, dy = grid.dx, grid.dy
        ξ = basis.ξ
        delta = min(obs.radius, 1.5 * max(dx, dy))

        outside_ok = true
        core_ok = true
        trans_ok = true
        n_core = 0
        n_trans = 0
        for iy in 1:8, ix in 1:8, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            r = sqrt(x^2 + y^2)

            if r >= obs.radius
                outside_ok &=
                    fields.Bx[ax, ay, ix, iy] == 1.0 &&
                    fields.By[ax, ay, ix, iy] == 2.0 &&
                    fields.Bz[ax, ay, ix, iy] == 3.0 &&
                    fields.Ex[ax, ay, ix, iy] == 4.0 &&
                    fields.Ey[ax, ay, ix, iy] == 5.0 &&
                    fields.Ez[ax, ay, ix, iy] == 6.0 &&
                    fields.psi[ax, ay, ix, iy] == 0.5
            elseif r <= obs.radius - delta
                n_core += 1
                core_ok &=
                    fields.Ex[ax, ay, ix, iy] == 0.0 &&
                    fields.Ey[ax, ay, ix, iy] == 0.0 &&
                    fields.Ez[ax, ay, ix, iy] == 0.0 &&
                    fields.psi[ax, ay, ix, iy] == 0.0 &&
                    isapprox(fields.Bx[ax, ay, ix, iy], 1.0 * exp(-0.1)) &&
                    isapprox(fields.By[ax, ay, ix, iy], 2.0 * exp(-0.1)) &&
                    isapprox(fields.Bz[ax, ay, ix, iy], 3.0 * exp(-0.1))
            else
                n_trans += 1
                trans_ok &=
                    0.0 < fields.Ex[ax, ay, ix, iy] < 4.0 &&
                    1.0 * exp(-0.1) < fields.Bx[ax, ay, ix, iy] < 1.0
            end
        end
        @test n_core > 0 && n_trans > 0
        @test outside_ok && core_ok && trans_ok

        # Test asymptotic core shielding after multiple subcycled calls
        for _ in 1:50
            apply_obstacle_fields_2d!(fields, obs, grid, basis)
        end
        # Deep core B should be decayed to near zero (exp(-0.1 * 51) ≈ 6e-3)
        @test fields.Bx[4, 4, 4, 4] < 0.01 || fields.Bx[1, 1, 5, 5] < 0.01
    end

    @testset "3. Dielectric vs Conducting Core Magnetic Field Penetration" begin
        res2d = create_dense_grid_2d3v(backend; Nx = 8, Ny = 8, Nv = (4, 4, 4), x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0))
        fields = res2d.fields
        grid = res2d.grid

        fields.Bx .= 1.5
        fields.By .= -0.8
        fields.Bz .= 0.4
        fields.Ex .= 2.0

        obs_dielectric = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.5, field_bc = :dielectric)
        for _ in 1:20
            apply_obstacle_fields_2d!(fields, obs_dielectric, grid, basis)
        end

        # In dielectric, magnetic field penetrates freely with ZERO attenuation
        @test all(fields.Bx .== 1.5)
        @test all(fields.By .== -0.8)
        @test all(fields.Bz .== 0.4)
        # But electric field is smoothly damped in the core
        @test fields.Ex[4, 4, 4, 4] == 0.0 || fields.Ex[1, 1, 5, 5] == 0.0
    end

    @testset "4. Gibbs Ringing Suppression (Smooth vs Boolean Clamp)" begin
        res2d = create_dense_grid_2d3v(backend; Nx = 12, Ny = 12, Nv = (1, 1, 1), x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0))
        fields_smooth = res2d.fields
        fields_raw = deepcopy(fields_smooth)
        grid = res2d.grid

        # Set external electric field representing solar wind -u x B
        fields_smooth.Ey .= 1.0
        fields_raw.Ey .= 1.0

        obs_smooth = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.0, field_bc = :conducting)
        apply_obstacle_fields_2d!(fields_smooth, obs_smooth, grid, basis)

        # Raw boolean knife-edge clamp
        dx, dy = grid.dx, grid.dy
        ξ = basis.ξ
        for iy in 1:12, ix in 1:12, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            if x^2 + y^2 <= 1.0^2
                fields_raw.Ey[ax, ay, ix, iy] = 0.0
            end
        end

        # Compute spatial derivative dEy/dx for both
        dEy_dx_smooth = similar(fields_smooth.Ey)
        dEy_dx_raw = similar(fields_raw.Ey)
        LingXiaoBoltz.FieldSolver2D.spatial_derivative_gll_2d_x!(dEy_dx_smooth, fields_smooth.Ey, basis, grid.dx_inv; periodic = false)
        LingXiaoBoltz.FieldSolver2D.spatial_derivative_gll_2d_x!(dEy_dx_raw, fields_raw.Ey, basis, grid.dx_inv; periodic = false)

        max_grad_smooth = maximum(abs.(dEy_dx_smooth))
        max_grad_raw = maximum(abs.(dEy_dx_raw))

        # Smooth mollifier must substantially reduce peak spatial derivative spike compared to boolean step
        @test max_grad_smooth < 0.6 * max_grad_raw
    end

    @testset "5. 3D Conducting Boundary Verification" begin
        Nx, Ny, Nz = 6, 6, 6
        dx, dy, dz = 1.0, 1.0, 1.0
        xmin, ymin, zmin = -3.0, -3.0, -3.0
        Bx = ones(Float64, 4, 4, 4, Nx, Ny, Nz)
        By = fill(2.0, 4, 4, 4, Nx, Ny, Nz)
        Bz = fill(3.0, 4, 4, 4, Nx, Ny, Nz)
        Ex = fill(4.0, 4, 4, 4, Nx, Ny, Nz)
        Ey = fill(5.0, 4, 4, 4, Nx, Ny, Nz)
        Ez = fill(6.0, 4, 4, 4, Nx, Ny, Nz)
        psi = fill(0.5, 4, 4, 4, Nx, Ny, Nz)

        obs3d = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.2, field_bc = :conducting, penalization_rate = 0.2)
        apply_obstacle_fields_3d!(Bx, By, Bz, Ex, Ey, Ez, psi, obs3d, xmin, ymin, zmin, dx, dy, dz, basis)

        # Outside obstacle: unmodified
        @test Bx[1, 1, 1, 1, 1, 1] == 1.0
        @test By[1, 1, 1, 1, 1, 1] == 2.0
        @test Bz[1, 1, 1, 1, 1, 1] == 3.0
        @test Ex[1, 1, 1, 1, 1, 1] == 4.0

        # Inside core: fields are damped
        delta = min(obs3d.radius, 1.5 * max(dx, dy, dz))
        @test delta == 1.2
        # Center cell is ix=3,4, iy=3,4, iz=3,4
        @test Ex[4, 4, 4, 3, 3, 3] < 4.0
        @test Bx[4, 4, 4, 3, 3, 3] < 1.0
    end

    @testset "6. Zero Runtime Heap Allocations" begin
        res2d = create_dense_grid_2d3v(backend; Nx = 6, Ny = 6, Nv = (4, 4, 4), x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0))
        fields = res2d.fields
        grid = res2d.grid
        obs = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.0, field_bc = :conducting)

        # Warm up
        apply_obstacle_fields_2d!(fields, obs, grid, basis)

        # Verify 0 heap allocations
        allocs = @allocated apply_obstacle_fields_2d!(fields, obs, grid, basis)
        @test allocs == 0
    end
end
