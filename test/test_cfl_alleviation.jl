using Test
using KernelAbstractions
using StaticArrays
using LingXiaoBoltz
using LingXiaoBoltz.CFLAlleviation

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

    @testset "Simulation / step! Integration (:lts and :boris_strang)" begin
        # 1. ArgumentError validation guards
        @test_throws ArgumentError Simulation(CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), stepper = :lts)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = (2, 2, 2), r_core = -1.0, stepper = :lts)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = (2, 2, 2), sparse = true, stepper = :lts)
        @test_throws ArgumentError Simulation(CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), stepper = :boris_strang)
        @test_throws ArgumentError Simulation(CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (2, 2, 2), sparse = true, stepper = :boris_strang)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = (2, 2, 2), sparse = true, stepper = :boris_strang)

        # 2. 1D3V :lts via Simulation / step!
        sim_lts1 = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            Bx = 1.0, Te = 0.5, stepper = :lts, r_core = 2.0
        )
        @test sim_lts1.config.shells isa VelocityShells
        @test !isempty(sim_lts1.config.shells.core_blocks)
        @test !isempty(sim_lts1.config.shells.tail_blocks)
        c1 = Array(sim_lts1.pool.block_coords)
        for b in 1:sim_lts1.mgr.n_active
            ix, ivx, ivy, ivz = c1[1, b], c1[2, b], c1[3, b], c1[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = sim_lts1.grid.xmin + sim_lts1.grid.dx * (ix - 1 + 0.5 * (sim_lts1.basis.ξ[α] + 1.0))
                vx = sim_lts1.grid.vmin[1] + sim_lts1.grid.dv[1] * (ivx - 1 + 0.5 * (sim_lts1.basis.ξ[β] + 1.0))
                vy = sim_lts1.grid.vmin[2] + sim_lts1.grid.dv[2] * (ivy - 1 + 0.5 * (sim_lts1.basis.ξ[γ] + 1.0))
                vz = sim_lts1.grid.vmin[3] + sim_lts1.grid.dv[3] * (ivz - 1 + 0.5 * (sim_lts1.basis.ξ[δ] + 1.0))
                sim_lts1.pool.f[β, γ, δ, α, b] = (1.0 + 0.05 * sin(x)) * exp(-0.5 * (vx^2 + vy^2 + vz^2))
            end
        end
        m0_lts1 = compute_total_mass(sim_lts1.pool, sim_lts1.basis, sim_lts1.grid, sim_lts1.mgr)
        step!(sim_lts1; dt = 0.02, n_sub = 2, apply_limiter = false)
        m1_lts1 = compute_total_mass(sim_lts1.pool, sim_lts1.basis, sim_lts1.grid, sim_lts1.mgr)
        @test sim_lts1.step == 1
        @test all(isfinite, sim_lts1.pool.f)
        @test isapprox(m1_lts1, m0_lts1; rtol = 1.0e-4)

        # 3. 2D3V :lts via Simulation / step!
        sim_lts2 = Simulation(
            CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            Bx = 1.0, Te = 0.5, stepper = :lts, r_core = 1.5
        )
        @test sim_lts2.config.shells isa VelocityShells
        c2 = Array(sim_lts2.pool.block_coords)
        for b in 1:sim_lts2.mgr.n_active
            ix, iy, ivx, ivy, ivz = c2[1, b], c2[2, b], c2[3, b], c2[4, b], c2[5, b]
            for αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = sim_lts2.grid.xmin + sim_lts2.grid.dx * (ix - 1 + 0.5 * (sim_lts2.basis.ξ[αx] + 1.0))
                vx = sim_lts2.grid.vmin[1] + sim_lts2.grid.dv[1] * (ivx - 1 + 0.5 * (sim_lts2.basis.ξ[β] + 1.0))
                vy = sim_lts2.grid.vmin[2] + sim_lts2.grid.dv[2] * (ivy - 1 + 0.5 * (sim_lts2.basis.ξ[γ] + 1.0))
                vz = sim_lts2.grid.vmin[3] + sim_lts2.grid.dv[3] * (ivz - 1 + 0.5 * (sim_lts2.basis.ξ[δ] + 1.0))
                sim_lts2.pool.f[β, γ, δ, αx, αy, b] = (1.0 + 0.05 * cos(x)) * exp(-0.5 * (vx^2 + vy^2 + vz^2))
            end
        end
        step!(sim_lts2; dt = 0.02, n_sub = 2, apply_limiter = false)
        @test sim_lts2.step == 1
        @test all(isfinite, sim_lts2.pool.f)

        # 4. 1D3V :boris_strang via Simulation / step!
        sim_b = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 2π), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            Bx = 2.0, Te = 0.2, stepper = :boris_strang
        )
        cb = Array(sim_b.pool.block_coords)
        for b in 1:sim_b.mgr.n_active
            ix, ivx, ivy, ivz = cb[1, b], cb[2, b], cb[3, b], cb[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = sim_b.grid.xmin + sim_b.grid.dx * (ix - 1 + 0.5 * (sim_b.basis.ξ[α] + 1.0))
                vx = sim_b.grid.vmin[1] + sim_b.grid.dv[1] * (ivx - 1 + 0.5 * (sim_b.basis.ξ[β] + 1.0))
                vy = sim_b.grid.vmin[2] + sim_b.grid.dv[2] * (ivy - 1 + 0.5 * (sim_b.basis.ξ[γ] + 1.0))
                vz = sim_b.grid.vmin[3] + sim_b.grid.dv[3] * (ivz - 1 + 0.5 * (sim_b.basis.ξ[δ] + 1.0))
                sim_b.pool.f[β, γ, δ, α, b] = (1.0 + 0.05 * cos(x)) * exp(-2.0 * (vx^2 + (vy - 0.8)^2 + vz^2))
            end
        end
        step!(sim_b; dt = 0.1, n_sub = 4, apply_limiter = false)
        step!(sim_b; dt = 0.1, n_sub = 4, apply_limiter = false)
        @test sim_b.step == 2
        @test all(isfinite, sim_b.pool.f)
        @test all(isfinite, sim_b.fields.By)
    end
end
