using Test
using StaticArrays
using KernelAbstractions
using VlasovDG
using VlasovDG.CFLAlleviation: boris_rotation_step_3d!

@testset "Full 3D3V Phase-Space Architecture (6D Kinetic DG)" begin
    backend = CPU()
    basis = gll_basis4(Float64)

    @testset "3D3V Grid Creation & Neighbor Table" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (-1.0, 1.0), y_bounds = (-2.0, 2.0), z_bounds = (-3.0, 3.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            periodic_x = true, periodic_y = true, periodic_z = true
        )
        grid = res3d.grid
        fields = res3d.fields
        pool = res3d.pool
        mgr = res3d.mgr

        @test grid.dx ≈ 1.0
        @test grid.dy ≈ 2.0
        @test grid.dz ≈ 3.0
        @test grid.dx_inv ≈ 1.0
        @test grid.dy_inv ≈ 0.5
        @test grid.dz_inv ≈ 1.0 / 3.0

        # Field dimensions (4, 4, 4, Nx, Ny, Nz)
        @test size(fields.Bx) == (4, 4, 4, Nx, Ny, Nz)
        @test size(fields.n) == (4, 4, 4, Nx, Ny, Nz)

        # Pool dimensions (4, 4, 4, 4, 4, 4, total_blocks)
        total_blocks = Nx * Ny * Nz * 4 * 4 * 4
        @test mgr.n_active == total_blocks
        @test size(pool.f) == (4, 4, 4, 4, 4, 4, total_blocks)
        @test size(pool.neighbors) == (12, total_blocks)
        @test size(pool.block_coords) == (6, total_blocks)

        # Periodic wrapping checks in 12-neighbor table
        # Block 1: ix=1, iy=1, iz=1, ivx=1, ivy=1, ivz=1
        # +x neighbor (face 1): ix=2
        @test pool.neighbors[1, 1] > 0
        # -x neighbor (face 2): periodic wrap to ix=Nx=2
        @test pool.neighbors[2, 1] > 0
        # +z neighbor (face 5): iz=2
        @test pool.neighbors[5, 1] > 0
        # -z neighbor (face 6): periodic wrap to iz=Nz=2
        @test pool.neighbors[6, 1] > 0
    end

    @testset "3D SBP-SAT Spatial Derivatives & GLM Divergence Cleaning" begin
        Nx, Ny, Nz = 4, 4, 4
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz,
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π)
        )
        grid = res3d.grid
        fields = res3d.fields
        ξ = basis.ξ

        # Test function u(x, y, z) = sin(x) * cos(y) * sin(z)
        u = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        du_dx = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        du_dy = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        du_dz = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)

        dx = grid.dx
        dy = grid.dy
        dz = grid.dz

        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:4, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            z = grid.zmin + (iz - 1) * dz + 0.5 * (ξ[az] + 1.0) * dz
            u[ax, ay, az, ix, iy, iz] = sin(x) * cos(y) * sin(z)
        end

        spatial_derivative_gll_3d_x!(du_dx, u, basis, grid.dx_inv; periodic = true)
        spatial_derivative_gll_3d_y!(du_dy, u, basis, grid.dy_inv; periodic = true)
        spatial_derivative_gll_3d_z!(du_dz, u, basis, grid.dz_inv; periodic = true)

        # Check interior nodes (avoid high-frequency boundary traces in 4th-order GLL)
        err_x = 0.0
        err_y = 0.0
        err_z = 0.0
        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 2:3, ay in 2:3, ax in 2:3
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            z = grid.zmin + (iz - 1) * dz + 0.5 * (ξ[az] + 1.0) * dz

            exact_dx = cos(x) * cos(y) * sin(z)
            exact_dy = -sin(x) * sin(y) * sin(z)
            exact_dz = sin(x) * cos(y) * cos(z)

            err_x = max(err_x, abs(du_dx[ax, ay, az, ix, iy, iz] - exact_dx))
            err_y = max(err_y, abs(du_dy[ax, ay, az, ix, iy, iz] - exact_dy))
            err_z = max(err_z, abs(du_dz[ax, ay, az, ix, iy, iz] - exact_dz))
        end

        @test err_x < 0.05
        @test err_y < 0.05
        @test err_z < 0.05

        # 3D Ohm's law and Faraday-GLM subcycling
        fields.Bx .= 1.0
        fields.By .= 0.5
        fields.Bz .= 0.2
        fields.n .= 1.0
        fields.ux .= 0.1
        fields.uy .= -0.2
        fields.uz .= 0.05

        compute_ohm_electric_field_3d!(
            fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
            Te = 0.0, eta = 0.01, periodic = true
        )
        @test all(isfinite, fields.Ex)
        @test all(isfinite, fields.Ey)
        @test all(isfinite, fields.Ez)

        # Subcycled solver step
        solve_fields_subcycled_3d!(fields, basis, grid, 0.01; n_sub = 3, Te = 0.0, eta = 0.01, periodic = true)
        @test all(isfinite, fields.Bx)
        @test all(isfinite, fields.By)
        @test all(isfinite, fields.Bz)
        @test all(isfinite, fields.psi)
    end

    @testset "3D3V Moment Reductions" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
        )
        grid = res3d.grid
        pool = res3d.pool
        fields = res3d.fields
        mgr = res3d.mgr
        total_blocks = mgr.n_active

        # Initialize with Maxwellian: n0 = 1.0, u0 = (0.5, -0.3, 0.2), vth = 1.0
        n0 = 1.0
        u0 = SVector(0.5, -0.3, 0.2)
        vth2 = 2.0 * 1.0^2
        norm_c = n0 / ((2π * 1.0^2)^1.5)
        ξ = basis.ξ

        for b in 1:total_blocks
            ivx = pool.block_coords[4, b]
            ivy = pool.block_coords[5, b]
            ivz = pool.block_coords[6, b]

            for az in 1:4, ay in 1:4, ax in 1:4
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))

                    dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                    pool.f[β, γ, δ, ax, ay, az, b] = norm_c * exp(-dist2 / vth2)
                end
            end
        end

        compute_moments_3d!(fields, pool, basis, grid, total_blocks)

        # In interior, density should be very close to 1.0 and velocities close to u0
        @test all(x -> isapprox(x, 1.0, atol = 0.05), fields.n)
        @test all(x -> isapprox(x, 0.5, atol = 0.05), fields.ux)
        @test all(x -> isapprox(x, -0.3, atol = 0.05), fields.uy)
        @test all(x -> isapprox(x, 0.2, atol = 0.05), fields.uz)
    end

    @testset "6D DG-GLL Vlasov RHS & Stage Update" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
        )
        pool = res3d.pool
        fields = res3d.fields
        grid = res3d.grid
        mgr = res3d.mgr
        total_blocks = mgr.n_active

        # Uniform distribution with zero acceleration => free-stream preservation (RHS = 0)
        pool.f .= 1.0
        fields.Ex .= 0.0
        fields.Ey .= 0.0
        fields.Ez .= 0.0
        fields.Bx .= 0.0
        fields.By .= 0.0
        fields.Bz .= 0.0

        vlasov_dg_rhs_3d!(pool, fields, basis, grid, total_blocks)
        @test maximum(abs.(pool.rhs)) < 1.0e-12

        # Test fused stage update
        copyto!(pool.f0, pool.f)
        vlasov_dg_stage_update_3d!(
            pool.f, pool.f0, pool.f0, 1.0, 0.0, 0.01,
            pool, fields, basis, grid, total_blocks
        )
        @test maximum(abs.(pool.f .- 1.0)) < 1.0e-12
    end

    @testset "3D3V Zhang-Shu Positivity Limiter" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv
        )
        pool = res3d.pool
        mgr = res3d.mgr
        total_blocks = mgr.n_active

        # Initialize positive distribution, then introduce negative undershoots
        pool.f .= 1.0
        pool.f[1, 1, 1, 1, 1, 1, 1] = -0.5
        pool.f[2, 3, 4, 2, 3, 4, 2] = -0.2

        w = basis.w
        w_all = zeros(Float64, 4, 4, 4, 4, 4, 4)
        for az in 1:4, ay in 1:4, ax in 1:4, vz in 1:4, vy in 1:4, vx in 1:4
            w_all[vx, vy, vz, ax, ay, az] = w[vx] * w[vy] * w[vz] * w[ax] * w[ay] * w[az]
        end

        # Cell 1 initial integral
        mass_before = sum(pool.f[:, :, :, :, :, :, 1] .* w_all)

        zhang_shu_limiter_3d!(pool, basis, total_blocks)

        # Verify positivity
        @test minimum(pool.f) >= 0.0

        # Verify mass conservation
        mass_after = sum(pool.f[:, :, :, :, :, :, 1] .* w_all)
        @test mass_after ≈ mass_before atol = 1.0e-13
    end

    @testset "3D3V Boris Rotational Splitting" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
        )
        pool = res3d.pool
        fields = res3d.fields
        grid = res3d.grid
        mgr = res3d.mgr
        total_blocks = mgr.n_active

        # Set uniform vertical magnetic field Bz = 1.0, Bx = By = 0
        fields.Bx .= 0.0
        fields.By .= 0.0
        fields.Bz .= 1.0

        # Ion gyro-frequency: qm * Bz = 1.0 * 1.0 = 1.0 rad/s
        # Quarter gyration: dt = π / 2 ≈ 1.5707963
        dt_quarter = π / 2.0

        # Initialize distribution centered at vx = 1.0, vy = 0.0, vz = 0.0
        ξ = basis.ξ
        for b in 1:total_blocks
            ivx = pool.block_coords[4, b]
            ivy = pool.block_coords[5, b]
            ivz = pool.block_coords[6, b]

            for az in 1:4, ay in 1:4, ax in 1:4
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))

                    dist2 = (vx - 1.0)^2 + (vy - 0.0)^2 + (vz - 0.0)^2
                    pool.f[β, γ, δ, ax, ay, az, b] = exp(-dist2 / 0.5)
                end
            end
        end

        copyto!(pool.f0, pool.f)
        boris_rotation_step_3d!(pool.f, pool.f0, pool, fields, basis, grid, dt_quarter; n_active = total_blocks)

        # After π/2 rotation about z-axis, peak should rotate from (vx=1, vy=0) to (vx=0, vy=-1)
        compute_moments_3d!(fields, pool, basis, grid, total_blocks)
        # Average flow velocity should show vy negative and vx near 0
        @test all(fields.uy .< -0.5)
        @test all(abs.(fields.ux) .< 0.4)
    end

    @testset "3D Rectilinear VTK Export" begin
        Nx, Ny, Nz = 2, 2, 2
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
        )
        fields = res3d.fields
        grid = res3d.grid

        fields.Bx .= 1.2
        fields.Ey .= -0.4
        fields.n .= 2.5

        tmp_file = joinpath(tempdir(), "test_fields_3d")
        vtk_path = write_vtk_fields(tmp_file, grid, basis, fields)
        @test isfile(vtk_path[1])
        @test filesize(vtk_path[1]) > 0
        rm(vtk_path[1], force = true)
    end
end
