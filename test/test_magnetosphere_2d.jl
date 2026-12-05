using Test
using LingXiaoBoltz
using KernelAbstractions
using StaticArrays

@isdefined(include_example) || include(joinpath(@__DIR__, "test_utils.jl"))
const _ExMag2D = include_example("magnetosphere_2d.jl")
using ._ExMag2D: setup_magnetosphere_2d, run_magnetosphere_2d

@testset "2D Magnetosphere & Conducting Obstacle" begin
    backend = CPU()
    FT = Float64

    @test !isdefined(LingXiaoBoltz, :PIDTimeStepController)
    @test !isdefined(LingXiaoBoltz, :step_adaptive!)

    @testset "LineDipole2D Solenoidal Exactness" begin
        # Test 2D in-plane line dipole analytical formulation
        moment = 3.0
        rc = 0.8
        dipole = LineDipole2D(center = (0.0, 0.0), moment = moment, core_radius = rc)

        # 1. Check equatorial northward field on sunward side (x < 0, y = 0)
        x_subsolar = -2.5
        B_sub = evaluate_background_field(dipole, x_subsolar, 0.0)
        @test B_sub[1] == 0.0
        @test B_sub[2] ≈ moment / (x_subsolar^2)  # By = M / x^2 > 0
        @test B_sub[3] == 0.0

        # 2. Check 2D divergence free condition: ∂Bx/∂x + ∂By/∂y ≡ 0
        # Finite difference divergence test on arbitrary point (x, y) outside core
        x0, y0 = -2.0, 1.5
        eps = 1.0e-6
        Bx_px = evaluate_background_field(dipole, x0 + eps, y0)[1]
        Bx_mx = evaluate_background_field(dipole, x0 - eps, y0)[1]
        By_py = evaluate_background_field(dipole, x0, y0 + eps)[2]
        By_my = evaluate_background_field(dipole, x0, y0 - eps)[2]

        div_B = (Bx_px - Bx_mx) / (2 * eps) + (By_py - By_my) / (2 * eps)
        @test abs(div_B) < 1.0e-10

        # 3. Check regularized core radius: no singularity at origin
        B_origin = evaluate_background_field(dipole, 0.0, 0.0)
        @test all(isfinite, B_origin)
        @test B_origin[1] == 0.0
        @test B_origin[2] ≈ 0.0  # By at origin is (0 - 0)/rc^4 = 0
    end

    @testset "2D Magnetosphere Setup & Boundary Conditions" begin
        setup = setup_magnetosphere_2d(
            Nx = 4,
            Ny = 4,
            Nv = (1, 1, 1),
            radius = 1.0,
            dipole_moment = 2.0,
            u_inflow = 1.5,
            B_imf = -0.3
        )
        sim = setup.sim
        fields = sim.fields
        pool = sim.pool
        grid = sim.grid
        basis = sim.basis

        # Verify inflow boundary
        @test setup.bcs.x_min isa InflowBoundary
        @test setup.bcs.x_min.u0[1] == 1.5
        @test setup.bcs.x_min.B1_ext[2] == -0.3

        # Verify superconducting obstacle boundary masking at origin
        # Inside obstacle r <= radius (at (x,y)=(0,0)), fields.Ex, Ey, Ez, Bx, By, Bz should be 0
        @test is_inside_obstacle(setup.obstacle, 0.0, 0.0, 0.0)
        @test !is_inside_obstacle(setup.obstacle, -3.0, 0.0, 0.0)

        # Background field arrays populated
        @test maximum(abs, setup.B0y) > 0.0
    end

    @testset "2D Magnetosphere Simulation Run & CFL Stepping" begin
        # Execute 3 CFL-constrained steps including background dipole B0
        res = run_magnetosphere_2d(
            Nx = 4,
            Ny = 4,
            Nv = (1, 1, 1),
            n_steps = 3,
            dipole_moment = 2.0,
            radius = 1.0
        )

        setup = setup_magnetosphere_2d(
            Nx = 4,
            Ny = 4,
            Nv = (1, 1, 1),
            dipole_moment = 2.0,
            radius = 1.0
        )
        dt_no_b0 = compute_vlasov_dt(
            setup.sim.grid, setup.sim.fields, setup.sim.basis; c_cfl = setup.sim.cfl
        )
        @test res.dt_history[1] < dt_no_b0

        @test length(res.times) == 4
        @test length(res.dt_history) == 3
        @test all(dt -> 1.0e-5 <= dt <= 0.05, res.dt_history)
        @test issorted(res.times)

        # Verify monotonic grid and non-negativity of density
        @test issorted(res.x)
        @test issorted(res.y)
        @test size(res.n) == (1 + 3 * 4, 1 + 3 * 4)
        @test all(n -> n >= 0.0, res.n)
        @test all(isfinite, res.Bx)
        @test all(isfinite, res.By)
        @test all(isfinite, res.Bz)
    end

    @testset "Specialized Magnetospheric Diagnostics" begin
        grid2, pool2, fields2, mgr2 = create_dense_grid_2d3v(
            backend;
            Nx = 4,
            Ny = 4,
            Nv = (1, 1, 1),
            x_bounds = (-6.0, 6.0),
            y_bounds = (-4.0, 4.0)
        )
        basis = gll_basis4(FT)
        fields2.n .= 1.0
        fields2.By .= -0.3
        B0y = zeros(FT, 4, 4, 4, 4)
        # Put positive By in inner elements
        B0y[:, :, 3:4, :] .= 0.8

        # 1. Standoff diagnostic
        diag_standoff = compute_magnetosphere_standoff(fields2, basis, grid2; B0y = B0y, x_planet = 0.0)
        @test isfinite(diag_standoff.jump_ratio)
        @test diag_standoff.jump_ratio >= 1.0

        # 2. Reconnection rate diagnostic
        diag_reconn = compute_reconnection_rate(fields2, basis, grid2; B0y = B0y)
        @test isfinite(diag_reconn.reconnection_rate)
        @test diag_reconn.vA_inflow > 0.0

        # 3. Hall quadrupole diagnostic
        fields2.Bz[1, 1, 2, 2] = -0.15
        fields2.Bz[1, 1, 2, 3] = 0.15
        diag_hall = compute_hall_quadrupole(fields2, basis, grid2)
        @test diag_hall.Bz_amplitude ≈ 0.15
        @test diag_hall.Bz_min ≈ -0.15
        @test diag_hall.Bz_max ≈ 0.15
    end

    @testset "Publication CairoMakie Plotting Recipe" begin
        if Base.find_package("CairoMakie") !== nothing
            include(joinpath(@__DIR__, "..", "docs", "plotting.jl"))
            using .PlottingRecipes

            Nx, Ny = 8, 8
            x = collect(range(-6.0, 6.0, length = Nx))
            y = collect(range(-4.0, 4.0, length = Ny))
            mock_data = (
                x = x,
                y = y,
                n = ones(Nx, Ny),
                Bx = zeros(Nx, Ny),
                By = fill(-0.3, Nx, Ny),
                Bz = zeros(Nx, Ny),
                Ez = zeros(Nx, Ny),
                ux = fill(1.5, Nx, Ny),
                uy = zeros(Nx, Ny),
                u_mag = fill(1.5, Nx, Ny),
                B_mag = fill(0.3, Nx, Ny),
            )

            tmp_png = tempname() * ".png"
            out = plot_magnetosphere_2d(mock_data, tmp_png; R_obstacle = 1.0)
            @test isfile(tmp_png)
            @test filesize(tmp_png) > 10_000
            rm(tmp_png, force = true)
        else
            @test true
        end
    end

    @testset "Scaled Magnetosphere BCs, Reservoir, CFL Exclusion & 2D Boris-Strang" begin
        bg = LineDipole2D(; center = (0.0, 0.0), moment = 400.0, core_radius = 1.6)
        obs = SphericalObstacle(
            ;
            center = (0.0, 0.0, 0.0),
            radius = 3.2,
            particle_bc = :reservoir,
            field_bc = :conducting,
            reservoir_n = 0.35,
            reservoir_T = 0.0625,
            reservoir_r_max = 4.8,
            line_tied_B1 = true,
            FT = Float32,
        )
        b_imf = (0.0, -1.0, 0.0)
        x_lo_bc = InflowBoundary(
            ; n0 = 1.0, u0 = (3.5, 0.0, 0.0), T0 = 0.125,
            B1_ext = b_imf, shield_B0 = true, FT = Float32,
        )
        y_open_bc = InflowBoundary(
            ; n0 = 1.0, u0 = (3.5, 0.0, 0.0), T0 = 0.125,
            B1_ext = b_imf, shield_B0 = false, field_outflow = true, FT = Float32,
        )
        bcs = DomainBoundaries2D(
            ; x_min = x_lo_bc, x_max = OutflowBoundary(), y_min = y_open_bc, y_max = y_open_bc,
        )

        Nx, Ny = 8, 6
        P, Pv = 2, 2
        Nv = (6, 4, 4)
        sim = Simulation(
            CPU();
            dim = 2, Nx = Nx, Ny = Ny, Nv = Nv,
            P = P, Pv = Pv, FT = Float32, FTF = Float64,
            x_bounds = (-16.0, 16.0), y_bounds = (-12.0, 12.0),
            v_bounds = ((-4.0, 8.0), (-6.0, 6.0), (-6.0, 6.0)),
            periodic_x = false, periodic_y = false,
            stepper = :boris_strang, field_solver = :explicit_rk3,
            electron_model = :adiabatic, Te = 0.375, gamma_e = 5.0 / 3.0,
            cfl = 0.35, sparse = false,
        )

        B0x = zeros(Float64, P, P, Nx, Ny)
        B0y = zeros(Float64, P, P, Nx, Ny)
        B0z = zeros(Float64, P, P, Nx, Ny)
        ξ = sim.basis.ξ
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            x = Float64(sim.grid.xmin) + (ix - 1 + 0.5 * (Float64(ξ[ax]) + 1.0)) * Float64(sim.grid.dx)
            y = Float64(sim.grid.ymin) + (iy - 1 + 0.5 * (Float64(ξ[ay]) + 1.0)) * Float64(sim.grid.dy)
            b0 = evaluate_background_field(bg, x, y)
            B0x[ax, ay, ix, iy] = b0[1]
            B0y[ax, ay, ix, iy] = b0[2]
            B0z[ax, ay, ix, iy] = b0[3]
            sim.fields.By[ax, ay, ix, iy] = -1.0
        end

        # Fill uniform drifting Maxwellian on asymmetric vx box [-4, 8]
        ξv = sim.basis.ξ
        wv = sim.basis.w
        vth2 = Float32(0.25)
        qx = 0.0f0; qy = 0.0f0; qz = 0.0f0
        for ivx in 1:Nv[1], β in 1:Pv
            vx = sim.grid.vmin[1] + sim.grid.dv[1] * (Float32(ivx - 1) + 0.5f0 * (ξv[β] + 1.0f0))
            qx += wv[β] * exp(-(vx - 3.5f0)^2 / vth2)
        end
        qx *= 0.5f0 * sim.grid.dv[1]
        for ivy in 1:Nv[2], γ in 1:Pv
            vy = sim.grid.vmin[2] + sim.grid.dv[2] * (Float32(ivy - 1) + 0.5f0 * (ξv[γ] + 1.0f0))
            qy += wv[γ] * exp(-vy^2 / vth2)
        end
        qy *= 0.5f0 * sim.grid.dv[2]
        for ivz in 1:Nv[3], δ in 1:Pv
            vz = sim.grid.vmin[3] + sim.grid.dv[3] * (Float32(ivz - 1) + 0.5f0 * (ξv[δ] + 1.0f0))
            qz += wv[δ] * exp(-vz^2 / vth2)
        end
        qz *= 0.5f0 * sim.grid.dv[3]
        norm_c = 1.0f0 / (qx * qy * qz)
        for b in 1:sim.mgr.n_active
            ivx = sim.pool.block_coords[3, b]; ivy = sim.pool.block_coords[4, b]; ivz = sim.pool.block_coords[5, b]
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                vx = sim.grid.vmin[1] + sim.grid.dv[1] * (Float32(ivx - 1) + 0.5f0 * (ξv[β] + 1.0f0))
                vy = sim.grid.vmin[2] + sim.grid.dv[2] * (Float32(ivy - 1) + 0.5f0 * (ξv[γ] + 1.0f0))
                vz = sim.grid.vmin[3] + sim.grid.dv[3] * (Float32(ivz - 1) + 0.5f0 * (ξv[δ] + 1.0f0))
                fv = norm_c * exp(-((vx - 3.5f0)^2 + vy^2 + vz^2) / vth2)
                for ay in 1:P, ax in 1:P
                    sim.pool.f[β, γ, δ, ax, ay, b] = fv
                end
            end
        end

        apply_obstacle_particles_2d!(sim.pool, obs, sim.grid, sim.basis, sim.mgr.n_active)
        compute_moments_2d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active; n_floor = 0.01)
        apply_domain_boundaries_2d!(
            sim.fields, sim.pool, sim.basis, sim.grid, bcs, sim.mgr.n_active;
            B0x = B0x, B0y = B0y, B0z = B0z,
        )
        apply_obstacle_fields_2d!(sim.fields, obs, sim.grid, sim.basis; work = sim.work)

        # 1. Corner precedence: shielded inflow on x_min must hold even at y_min/y_max corners
        for iy in 1:Ny, ay in 1:P
            @test sim.fields.By[1, ay, 1, iy] + B0y[1, ay, 1, iy] ≈ -1.0 atol = 1.0e-12
            @test sim.fields.Ez[1, ay, 1, iy] ≈ 3.5 atol = 1.0e-12
        end

        # 2. 2D y_min / y_max InflowBoundary ghost buffers populated with positive values for incoming v
        @test maximum(sim.pool.f_bc_y_left) > 0.0f0
        @test maximum(sim.pool.f_bc_y_right) > 0.0f0

        # 3. Reservoir density floor inside core & line-tied B1
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            x = Float64(sim.grid.xmin) + (ix - 1 + 0.5 * (Float64(ξ[ax]) + 1.0)) * Float64(sim.grid.dx)
            y = Float64(sim.grid.ymin) + (iy - 1 + 0.5 * (Float64(ξ[ay]) + 1.0)) * Float64(sim.grid.dy)
            if hypot(x, y) < 1.5
                @test sim.fields.n[ax, ay, ix, iy] ≈ 0.35 rtol = 1.0e-3
                @test sim.fields.By[ax, ay, ix, iy] ≈ 0.0 atol = 1.0e-12
            end
        end

        # 4. Solid-cell CFL exclusion & boris_dt >> vlasov_dt
        dt_v = compute_vlasov_dt(
            sim.grid, sim.fields, sim.basis;
            c_cfl = sim.cfl, B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obs, Nv = sim.config.Nv,
        )
        dt_b = compute_boris_dt(sim; B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obs)
        @test compute_vlasov_dt(sim; B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obs) ≈ dt_b
        @test dt_b > 5.0 * dt_v

        # 5. Run 3 2D :boris_strang steps and verify corner + finiteness
        for _ in 1:3
            step!(
                sim;
                dt = dt_b,
                boundary_cond = bcs,
                obstacle = obs,
                B0x = B0x, B0y = B0y, B0z = B0z,
                eta = 0.005,
                n_floor = 0.01,
            )
        end
        @test sim.step == 3
        @test all(isfinite, sim.fields.n)
        @test all(isfinite, sim.fields.By)
        for iy in 1:Ny, ay in 1:P
            @test sim.fields.By[1, ay, 1, iy] + B0y[1, ay, 1, iy] ≈ -1.0 atol = 1.0e-12
            @test sim.fields.Ez[1, ay, 1, iy] ≈ 3.5 atol = 1.0e-12
        end
    end
end
