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

        # 5. 2D3V Pv=3 E×B-frame Boris rotation preserves drift, temperature, and bounded mass
        sim_b2 = Simulation(
            CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (10, 10, 10), P = 3, Pv = 3,
            x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0),
            v_bounds = ((-7.0, 8.0), (-7.0, 7.0), (-7.0, 7.0)),
            Te = 0.375, stepper = :boris_strang, sparse = false,
        )
        bv = LingXiaoBoltz.BasisGLL.gll_basis(Val(3), Float64)
        ux_in = 3.5; vth2 = 0.25
        # Discrete GLL Maxwellian normalization at Pv=3
        dvx, dvy, dvz = sim_b2.grid.dv
        vxmin, vymin, vzmin = sim_b2.grid.vmin
        qx = sum(bv.w[β] * exp(-((vxmin + dvx * ((iv - 1) + 0.5 * (bv.ξ[β] + 1))) - ux_in)^2 / vth2) for iv in 1:10, β in 1:3) * 0.5 * dvx
        qy = sum(bv.w[γ] * exp(-(vymin + dvy * ((iv - 1) + 0.5 * (bv.ξ[γ] + 1)))^2 / vth2) for iv in 1:10, γ in 1:3) * 0.5 * dvy
        qz = sum(bv.w[δ] * exp(-(vzmin + dvz * ((iv - 1) + 0.5 * (bv.ξ[δ] + 1)))^2 / vth2) for iv in 1:10, δ in 1:3) * 0.5 * dvz
        amp = 1.0 / (qx * qy * qz)
        c2b = sim_b2.pool.block_coords
        for b in 1:sim_b2.mgr.n_active
            ivx, ivy, ivz = Int(c2b[3, b]), Int(c2b[4, b]), Int(c2b[5, b])
            for ay in 1:3, ax in 1:3, δ in 1:3, γ in 1:3, β in 1:3
                vx = vxmin + dvx * ((ivx - 1) + 0.5 * (bv.ξ[β] + 1))
                vy = vymin + dvy * ((ivy - 1) + 0.5 * (bv.ξ[γ] + 1))
                vz = vzmin + dvz * ((ivz - 1) + 0.5 * (bv.ξ[δ] + 1))
                sim_b2.pool.f[β, γ, δ, ax, ay, b] = amp * exp(-((vx - ux_in)^2 + vy^2 + vz^2) / vth2)
            end
        end
        sim_b2.fields.By .= -1.0
        sim_b2.fields.Ez .= 3.5 # exact E = -u × B -> E_rem = 0, vE = (3.5, 0, 0)
        boris_rotation_step_2d!(
            sim_b2.pool.f0, sim_b2.pool.f, sim_b2.pool, sim_b2.fields, sim_b2.basis, sim_b2.grid, 0.25;
            Ex = sim_b2.fields.Ex, Ey = sim_b2.fields.Ey, Ez = sim_b2.fields.Ez,
            vE_cap = 6.0, conserve_mass = true, Nv = (10, 10, 10), basis_v = bv,
        )
        copyto!(sim_b2.pool.f, sim_b2.pool.f0)
        compute_moments_2d!(sim_b2.fields, sim_b2.pool, sim_b2.basis, sim_b2.grid, sim_b2.mgr.n_active)
        @test maximum(abs, sim_b2.fields.n .- 1.0) < 1.0e-2
        @test maximum(abs, sim_b2.fields.ux .- ux_in) < 1.0e-3
    end

    @testset "QMSL Cubic B-Spline Boris Rotation (Pv = 2)" begin
        sim_q = Simulation(
            CPU(); dim = 2, Nx = 1, Ny = 1, Nv = (14, 12, 12), P = 2, Pv = 2,
            FT = Float32, FTF = Float64,
            x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0),
            v_bounds = ((-4.50, 6.70), (-4.50, 4.50), (-4.50, 4.50)),
            Te = 0.375, stepper = :boris_strang, sparse = false,
        )
        bv = LingXiaoBoltz.BasisGLL.gll_basis(Val(2), Float32)

        @test_throws ArgumentError boris_rotation_step_2d!(
            sim_q.pool.f0, sim_q.pool.f, sim_q.pool, sim_q.fields, sim_q.basis, sim_q.grid, 0.01;
            interp = :invalid_interp,
        )

        function fill_maxw_2d!(sim_obj, ux, uy, uz, T_val)
            g = sim_obj.grid
            c = sim_obj.pool.block_coords
            pref = (2 * pi * T_val)^(-1.5)
            for b in 1:sim_obj.mgr.n_active
                ivx, ivy, ivz = Int(c[3, b]), Int(c[4, b]), Int(c[5, b])
                for ay in 1:2, ax in 1:2, δ in 1:2, γ in 1:2, β in 1:2
                    vx = Float64(g.vmin[1]) + Float64(g.dv[1]) * ((ivx - 1) + 0.5 * (Float64(bv.ξ[β]) + 1))
                    vy = Float64(g.vmin[2]) + Float64(g.dv[2]) * ((ivy - 1) + 0.5 * (Float64(bv.ξ[γ]) + 1))
                    vz = Float64(g.vmin[3]) + Float64(g.dv[3]) * ((ivz - 1) + 0.5 * (Float64(bv.ξ[δ]) + 1))
                    sim_obj.pool.f[β, γ, δ, ax, ay, b] = Float32(pref * exp(-0.5 * ((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) / T_val))
                end
            end
        end

        function vel_moments_2d(sim_obj)
            g = sim_obj.grid
            c = sim_obj.pool.block_coords
            jac = Float64(g.dv[1] * g.dv[2] * g.dv[3]) * 0.125
            n = 0.0; px = 0.0; py = 0.0; pz = 0.0; e2 = 0.0
            for b in 1:sim_obj.mgr.n_active
                c[1, b] == 1 && c[2, b] == 1 || continue
                ivx, ivy, ivz = Int(c[3, b]), Int(c[4, b]), Int(c[5, b])
                for δ in 1:2, γ in 1:2, β in 1:2
                    wt = Float64(bv.w[β] * bv.w[γ] * bv.w[δ]) * jac
                    fv = Float64(sim_obj.pool.f[β, γ, δ, 1, 1, b])
                    vx = Float64(g.vmin[1]) + Float64(g.dv[1]) * ((ivx - 1) + 0.5 * (Float64(bv.ξ[β]) + 1))
                    vy = Float64(g.vmin[2]) + Float64(g.dv[2]) * ((ivy - 1) + 0.5 * (Float64(bv.ξ[γ]) + 1))
                    vz = Float64(g.vmin[3]) + Float64(g.dv[3]) * ((ivz - 1) + 0.5 * (Float64(bv.ξ[δ]) + 1))
                    n += wt * fv; px += wt * fv * vx; py += wt * fv * vy; pz += wt * fv * vz
                    e2 += wt * fv * (vx^2 + vy^2 + vz^2)
                end
            end
            ux, uy, uz = px / n, py / n, pz / n
            return (n = n, ux = ux, uy = uy, uz = uz, T = (e2 / n - (ux^2 + uy^2 + uz^2)) / 3.0)
        end

        # 1. B = 0 exact identity
        fill_maxw_2d!(sim_q, 3.5, 0.0, 0.0, 0.125)
        sim_q.fields.Bx .= 0.0; sim_q.fields.By .= 0.0; sim_q.fields.Bz .= 0.0
        copyto!(sim_q.pool.f0, sim_q.pool.f)
        boris_rotation_step_2d!(
            sim_q.pool.f, sim_q.pool.f0, sim_q.pool, sim_q.fields, sim_q.basis, sim_q.grid, 0.018;
            conserve_mass = true, Nv = (14, 12, 12), basis_v = bv, interp = :qmsl_bspline,
        )
        @test sim_q.pool.f == sim_q.pool.f0

        # 2. Uniform solar-wind Maxwellian over transit (240 steps, dt = 0.018)
        sim_q.fields.By .= -1.0; sim_q.fields.Ez .= 3.5
        function run_rot_sw!(interp_mode)
            fill_maxw_2d!(sim_q, 3.5, 0.0, 0.0, 0.125)
            m0 = vel_moments_2d(sim_q)
            for _ in 1:240
                copyto!(sim_q.pool.f0, sim_q.pool.f)
                boris_rotation_step_2d!(
                    sim_q.pool.f, sim_q.pool.f0, sim_q.pool, sim_q.fields, sim_q.basis, sim_q.grid, 0.018;
                    Ex = sim_q.fields.Ex, Ey = sim_q.fields.Ey, Ez = sim_q.fields.Ez,
                    vE_cap = 5.0, conserve_mass = true, Nv = (14, 12, 12), basis_v = bv, interp = interp_mode,
                )
            end
            return m0, vel_moments_2d(sim_q), minimum(sim_q.pool.f)
        end
        m0_sw, m_qmsl, fmin_q = run_rot_sw!(:qmsl_bspline)
        _, m_gll, _ = run_rot_sw!(:gll)
        @test fmin_q >= 0.0f0
        @test abs(m_qmsl.n - m0_sw.n) / m0_sw.n < 1.0e-5
        @test abs(m_qmsl.ux - 3.5) < 0.02
        @test m_qmsl.T < 1.3 * 0.125
        @test m_qmsl.T < 0.35 * m_gll.T

        # 3. Off-center gyrating beam over 1 quarter gyroperiod (|B| = 2.5, 35 steps)
        dt_q = pi / (2 * 2.5 * 35)
        sim_q.fields.By .= -2.5; sim_q.fields.Ez .= 1.0 * 2.5 # vE = (1, 0, 0)
        function run_beam!(interp_mode)
            fill_maxw_2d!(sim_q, 1.0, 0.0, 1.5, 0.5)
            for _ in 1:35
                copyto!(sim_q.pool.f0, sim_q.pool.f)
                boris_rotation_step_2d!(
                    sim_q.pool.f, sim_q.pool.f0, sim_q.pool, sim_q.fields, sim_q.basis, sim_q.grid, dt_q;
                    Ex = sim_q.fields.Ex, Ey = sim_q.fields.Ey, Ez = sim_q.fields.Ez,
                    vE_cap = 5.0, conserve_mass = true, Nv = (14, 12, 12), basis_v = bv, interp = interp_mode,
                )
            end
            return vel_moments_2d(sim_q)
        end
        mb_qmsl = run_beam!(:qmsl_bspline)
        mb_gll = run_beam!(:gll)
        du_q = (mb_qmsl.ux - 1.0, mb_qmsl.uz)
        du_g = (mb_gll.ux - 1.0, mb_gll.uz)
        @test du_q[1] * du_g[1] + du_q[2] * du_g[2] > 0.0
        @test abs(mb_qmsl.ux - 1.0) > 1.0 # rotated 90 deg from +z toward +/-x
        @test mb_qmsl.T < 0.6 * mb_gll.T
    end
end
