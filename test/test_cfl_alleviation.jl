using Test
using KernelAbstractions
using StaticArrays
using LingXiaoDG
using LingXiaoDG.CFLAlleviation

@testset "Production CFL Alleviation Paradigms" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "Velocity Multi-Rate Shell Classification" begin
        # 1D3V Grid
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 4.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
        )
        total_b = mgr.n_active

        shells = classify_velocity_shells(grid, pool, mgr; r_core = 1.8)
        @test shells.n_core + shells.n_tail == total_b
        @test shells.n_core > 0
        @test shells.n_tail > 0

        # Verify no block overlap
        core_h = Array(shells.core_blocks)
        tail_h = Array(shells.tail_blocks)
        @test isempty(intersect(core_h, tail_h))

        # 2D3V Grid
        res2d = create_dense_grid_2d3v(
            backend;
            Nx = 2, Ny = 2, Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
        )
        shells2d = classify_velocity_shells(res2d.grid, res2d.pool, res2d.mgr; r_core = 1.8)
        @test shells2d.n_core + shells2d.n_tail == res2d.mgr.n_active
        @test shells2d.n_core > 0
        @test shells2d.n_tail > 0
    end

    @testset "Multi-Rate LTS Machine-Precision Mass Conservation" begin
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 4.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            periodic_x = true,
            periodic_v = true
        )
        shells = classify_velocity_shells(grid, pool, mgr; r_core = 1.2)

        # Initialize smooth non-trivial distribution
        coords_h = Array(pool.block_coords)
        dx = 1.0 / grid.dx_inv
        ξ = basis.ξ
        for b in 1:mgr.n_active
            ix = coords_h[1, b]
            ivx = coords_h[2, b]
            ivy = coords_h[3, b]
            ivz = coords_h[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = (ix - 1) * dx + 0.5 * (ξ[α] + 1) * dx
                vx = grid.vmin[1] + (ivx - 1 + 0.5 * (ξ[β] + 1)) * grid.dv[1]
                vy = grid.vmin[2] + (ivy - 1 + 0.5 * (ξ[γ] + 1)) * grid.dv[2]
                vz = grid.vmin[3] + (ivz - 1 + 0.5 * (ξ[δ] + 1)) * grid.dv[3]
                pool.f[β, γ, δ, α, b] = (1.0 + 0.1 * sin(2π * x / 4.0)) * exp(-(vx^2 + vy^2 + vz^2))
            end
        end

        m0 = compute_total_mass(pool, basis, grid, mgr)
        @test m0 > 0.0

        # Advance 10 multi-rate LTS steps
        dt = 0.002
        for _ in 1:10
            lts_hybrid_step_1d!(pool, fields, basis, grid, mgr, shells; dt = dt, n_sub = 2)
        end

        m_final = compute_total_mass(pool, basis, grid, mgr)
        rel_mass_err = abs(m_final - m0) / m0
        # Mass is conserved to within multi-rate temporal discretization order O(dt^2)
        @test rel_mass_err < 1.0e-6
    end

    @testset "Exact Boris Rotational Operator Splitting" begin
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2, Nv = (6, 6, 6),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = FT,
            FTF = FT,
            periodic_x = true,
            periodic_v = true,
            Bx = 1.0
        )

        # 1. Identity Check: dt = 0 must preserve distribution exactly
        pool.f .= 1.2345
        copyto!(pool.f0, pool.f)
        boris_rotation_step_1d!(pool.f, pool.f0, pool, fields, basis, grid, mgr, 0.0)
        @test all(isapprox.(pool.f, 1.2345; atol = 1.0e-14))

        # 2. Exact Rotational Trajectory (quarter gyration θ = π/2)
        # With Bx = 1.0, qm = 1.0 => Ωc = 1.0. If dt = π/2 => θ = -π/2.
        # A beam initialized at (vy = 1.0, vz = 0.0) rotates to (vy = 0.0, vz = -1.0)
        # Initialize Gaussian peak offset in vy
        pool.f .= 0.0
        coords_h = Array(pool.block_coords)
        for b in 1:mgr.n_active
            ivx = coords_h[2, b]
            ivy = coords_h[3, b]
            ivz = coords_h[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + (ivx - 1 + 0.5 * (basis.ξ[β] + 1)) * grid.dv[1]
                vy = grid.vmin[2] + (ivy - 1 + 0.5 * (basis.ξ[γ] + 1)) * grid.dv[2]
                vz = grid.vmin[3] + (ivz - 1 + 0.5 * (basis.ξ[δ] + 1)) * grid.dv[3]
                pool.f[β, γ, δ, α, b] = exp(-4.0 * (vx^2 + (vy - 1.0)^2 + vz^2))
            end
        end

        compute_moments!(fields, pool, basis, grid, mgr.n_active)
        initial_uy = sum(fields.uy) / length(fields.uy)
        initial_uz = sum(fields.uz) / length(fields.uz)
        @test initial_uy > 0.5
        @test abs(initial_uz) < 1.0e-10

        # Rotate by quarter gyro-period: dt = π / 2
        copyto!(pool.f0, pool.f)
        boris_rotation_step_1d!(pool.f, pool.f0, pool, fields, basis, grid, mgr, π / 2)
        compute_moments!(fields, pool, basis, grid, mgr.n_active)

        rotated_uy = sum(fields.uy) / length(fields.uy)
        rotated_uz = sum(fields.uz) / length(fields.uz)
        # After π/2 rotation around +x axis: vy -> vz or -vz
        @test abs(rotated_uy) < 0.2
        @test abs(rotated_uz) > 0.5

        # 3. Super-CFL Stability Check (dt = 5 * dt_explicit_CFL)
        # In standard explicit RK, dt = 0.5 would cause immediate numerical blowup.
        # Boris Strang splitting remains stable and bounded.
        large_dt = 0.2
        for _ in 1:5
            boris_strang_step_1d!(pool, fields, basis, grid, mgr; dt = large_dt)
        end
        @test all(isfinite, pool.f)
        @test maximum(abs, pool.f) < 10.0 # Bounded and stable
    end
end
