using Test
using LinearAlgebra
using StaticArrays
using KernelAbstractions
using LingXiaoBoltz
using LingXiaoBoltz.IMEX

@testset "Implicit-Explicit (IMEX) Time Steppers" begin

    @testset "IMEX Butcher Tableaux & Order Conditions" begin
        # 1. ARS(2,2,2)
        tab2 = ars222(FT = Float64)
        @test tab2.s == 3
        @test tab2.order == 2
        @test tab2.stiffly_accurate == true

        # Explicit tableau strictly lower triangular
        for i in 1:tab2.s, j in i:tab2.s
            @test tab2.A_exp[i, j] == 0.0
        end

        # Implicit tableau lower triangular with diagonal
        γ = tab2.A_imp[2, 2]
        @test isapprox(γ, 1.0 - 1.0 / sqrt(2.0); atol = 1.0e-14)
        @test tab2.A_imp[3, 3] == γ
        @test tab2.A_imp[1, 1] == 0.0

        # Row sum consistency: c_i = ∑ A_ij
        for i in 1:tab2.s
            @test isapprox(sum(tab2.A_exp[i, :]), tab2.c_exp[i]; atol = 1.0e-14)
            @test isapprox(sum(tab2.A_imp[i, :]), tab2.c_imp[i]; atol = 1.0e-14)
        end

        # Stiff accuracy: A_imp[s, :] == b_imp and A_exp[s, :] == b_exp
        @test isapprox(tab2.A_imp[3, :], tab2.b_imp; atol = 1.0e-14)
        @test isapprox(tab2.A_exp[3, :], tab2.b_exp; atol = 1.0e-14)

        # Float32 tableau
        tab2_32 = ars222(FT = Float32)
        @test eltype(tab2_32.A_exp) === Float32
        @test eltype(tab2_32.b_imp) === Float32

        # 2. ARS(4,4,3)
        tab3 = ars443(FT = Float64)
        @test tab3.s == 4
        @test tab3.order == 3
        for i in 1:tab3.s, j in i:tab3.s
            @test tab3.A_exp[i, j] == 0.0
        end
        for i in 1:tab3.s
            @test isapprox(sum(tab3.A_exp[i, :]), tab3.c_exp[i]; atol = 1.0e-12)
            @test isapprox(sum(tab3.A_imp[i, :]), tab3.c_imp[i]; atol = 1.0e-12)
        end
    end

    @testset "1D3V Operator Partitioning: F_exp + F_imp ≡ F_tot" begin
        backend = CPU()
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = Float64,
            FTF = Float64,
            Bx = 1.5
        )
        basis = gll_basis4(Float64)

        fields.By .= 1.2
        fields.Bz .= -0.8
        fields.Ex .= 0.3
        fields.Ey .= -0.4
        fields.Ez .= 0.5

        # Initialize smooth non-zero kinetic state
        for b in 1:mgr.n_active
            ix = pool.block_coords[1, b]
            ivx = pool.block_coords[2, b]
            ivy = pool.block_coords[3, b]
            ivz = pool.block_coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (basis.ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (basis.ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (basis.ξ[δ] + 1))
                pool.f[β, γ, δ, α, b] = exp(-(vx^2 + vy^2 + vz^2))
            end
        end

        # 1. Total standard RHS
        rhs_tot = zeros(Float64, size(pool.f))
        vlasov_dg_rhs!(pool, fields, basis, grid, mgr.n_active)
        rhs_tot .= pool.rhs

        # 2. Partitioned explicit spatial advection
        rhs_exp = zeros(Float64, size(pool.f))
        imex_spatial_advection_rhs_1d!(rhs_exp, pool.f, pool, grid, basis, mgr.n_active)

        # 3. Partitioned implicit velocity acceleration
        rhs_imp = zeros(Float64, size(pool.f))
        imex_velocity_acceleration_rhs_1d!(rhs_imp, pool.f, fields, pool, grid, basis, mgr.n_active)

        # Sum of operators must match total RHS to machine precision
        diff = maximum(abs, (rhs_exp .+ rhs_imp) .- rhs_tot)
        @test diff < 5.0e-14
    end

    @testset "2D3V Operator Partitioning: F_exp + F_imp ≡ F_tot" begin
        backend = CPU()
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = 2,
            Ny = 2,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 2.0),
            y_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = Float64,
            FTF = Float64
        )
        basis = gll_basis4(Float64)

        fields.Bx .= 1.0
        fields.By .= -0.5
        fields.Bz .= 1.2
        fields.Ex .= 0.2
        fields.Ey .= -0.3
        fields.Ez .= 0.4

        for b in 1:mgr.n_active
            for ay in 1:4, ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (0.5 * (basis.ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * (0.5 * (basis.ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * (0.5 * (basis.ξ[δ] + 1))
                pool.f[β, γ, δ, ax, ay, b] = exp(-(vx^2 + vy^2 + vz^2))
            end
        end

        rhs_tot = zeros(Float64, size(pool.f))
        vlasov_dg_rhs_2d!(pool, fields, basis, grid, mgr.n_active)
        rhs_tot .= pool.rhs

        rhs_exp = zeros(Float64, size(pool.f))
        imex_spatial_advection_rhs_2d!(rhs_exp, pool.f, pool, grid, basis, mgr.n_active)

        rhs_imp = zeros(Float64, size(pool.f))
        imex_velocity_acceleration_rhs_2d!(rhs_imp, pool.f, fields, pool, grid, basis, mgr.n_active)

        diff = maximum(abs, (rhs_exp .+ rhs_imp) .- rhs_tot)
        @test diff < 5.0e-14
    end

    @testset "Spatially-Decoupled Velocity Inversion (1D3V & 2D3V)" begin
        backend = CPU()
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            FT = Float64,
            FTF = Float64,
            Bx = 2.0
        )
        basis = gll_basis4(Float64)
        fields.By .= 1.5
        fields.Bz .= -2.0
        fields.Ex .= 0.4

        pool.f .= 1.0
        f_star = copy(pool.f)
        f_stage = zeros(Float64, size(pool.f))

        c_dt = 0.2928932 * 0.5
        solve_implicit_velocity_stage_1d!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt)

        # Check residual: f_stage - c_dt * F_imp(f_stage) == f_star
        F_imp_stage = zeros(Float64, size(pool.f))
        imex_velocity_acceleration_rhs_1d!(F_imp_stage, f_stage, fields, pool, grid, basis, mgr.n_active)
        residual = maximum(abs, (f_stage .- c_dt .* F_imp_stage) .- f_star)
        @test residual < 5.0e-13

        # 2D3V test
        grid2, pool2, fields2, mgr2 = create_dense_grid_2d3v(
            backend;
            Nx = 2, Ny = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
            v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            FT = Float64, FTF = Float64
        )
        fields2.Bx .= 1.0; fields2.By .= 1.5; fields2.Bz .= -2.0
        fields2.Ex .= 0.3; fields2.Ey .= -0.2

        pool2.f .= 1.0
        f2_star = copy(pool2.f)
        f2_stage = zeros(Float64, size(pool2.f))

        solve_implicit_velocity_stage_2d!(f2_stage, f2_star, fields2, pool2, grid2, basis, mgr2, c_dt)

        F2_imp_stage = zeros(Float64, size(pool2.f))
        imex_velocity_acceleration_rhs_2d!(F2_imp_stage, f2_stage, fields2, pool2, grid2, basis, mgr2.n_active)
        residual2 = maximum(abs, (f2_stage .- c_dt .* F2_imp_stage) .- f2_star)
        @test residual2 < 5.0e-13
    end

    @testset "Implicit stage at large c_dt: GMRES vs Gauss–Seidel" begin
        # Gyration couples the velocity blocks in closed loops, so plain block Gauss–Seidel
        # needs hundreds of sweeps at c_dt · Ω ≳ 1.  The default GMRES solver reaches the
        # converged solution; Gauss–Seidel with its default 30 sweeps does not, and warns.
        rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)
        vb = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            CPU(); Nx = 2, Nv = (3, 3, 3), x_bounds = (0.0, 2.0), v_bounds = vb, FT = Float64, FTF = Float64, Bx = 1.0
        )
        basis = gll_basis4(Float64)
        fields.By .= 1.2; fields.Bz .= 0.5
        fields.Ex .= 0.1 .* cos.(reshape(1:length(fields.Ex), size(fields.Ex)))
        f_star = 0.2 .+ 0.05 .* sin.(reshape(1:length(pool.f), size(pool.f)))
        c_dt = 3.0

        ref = similar(f_star)
        @test_logs (:warn, r"block sweeps stopped at n_sweeps") solve_implicit_velocity_stage_1d!(
            ref, f_star, fields, pool, grid, basis, mgr, c_dt;
            solver = :gauss_seidel, n_sweeps = 3000, sweep_tol = 0.0
        )
        out = similar(f_star)
        @test_logs solve_implicit_velocity_stage_1d!(out, f_star, fields, pool, grid, basis, mgr, c_dt)
        @test rel(out, ref) < 1.0e-12
        F_imp = similar(f_star)
        imex_velocity_acceleration_rhs_1d!(F_imp, out, fields, pool, grid, basis, mgr.n_active)
        @test maximum(abs, (out .- c_dt .* F_imp) .- f_star) / maximum(abs, f_star) < 1.0e-11

        gs = similar(f_star)
        @test_logs (:warn, r"block sweeps stopped at n_sweeps") solve_implicit_velocity_stage_1d!(
            gs, f_star, fields, pool, grid, basis, mgr, c_dt; solver = :gauss_seidel
        )
        @test rel(gs, ref) > 1.0e-8
        @test_logs (:warn, r"GMRES reached krylov_itmax") solve_implicit_velocity_stage_1d!(
            gs, f_star, fields, pool, grid, basis, mgr, c_dt; krylov_itmax = 3
        )
        @test_throws ArgumentError solve_implicit_velocity_stage_1d!(gs, f_star, fields, pool, grid, basis, mgr, c_dt; solver = :lu)

        # 2D3V, and agreement of the two solvers where Gauss–Seidel converges.
        grid2, pool2, fields2, mgr2 = create_dense_grid_2d3v(
            CPU(); Nx = 2, Ny = 1, Nv = (3, 3, 3), x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), v_bounds = vb, FT = Float64, FTF = Float64
        )
        fields2.Bx .= 1.0; fields2.By .= 0.6; fields2.Bz .= -0.4
        fields2.Ey .= 0.1 .* sin.(reshape(1:length(fields2.Ey), size(fields2.Ey)))
        f2_star = 0.2 .+ 0.05 .* cos.(reshape(1:length(pool2.f), size(pool2.f)))
        for c_dt2 in (0.1, 1.0)
            r2 = similar(f2_star); o2 = similar(f2_star)
            solve_implicit_velocity_stage_2d!(r2, f2_star, fields2, pool2, grid2, basis, mgr2, c_dt2; solver = :gauss_seidel, n_sweeps = 2000)
            solve_implicit_velocity_stage_2d!(o2, f2_star, fields2, pool2, grid2, basis, mgr2, c_dt2)
            @test rel(o2, r2) < 1.0e-12
        end
    end

    @testset "IMEX ARS(2,2,2) and ARS(4,4,3) Steppers & Mass Conservation" begin
        backend = CPU()
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 4,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 4.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = Float64,
            FTF = Float64,
            Bx = 2.0
        )
        basis = gll_basis4(Float64)
        fields.By .= 1.0
        fields.Bz .= -1.5

        # Initialize Gaussian wave packet
        for b in 1:mgr.n_active
            ix = pool.block_coords[1, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = (ix - 1) + 0.5 * (basis.ξ[α] + 1)
                vx = grid.vmin[1] + grid.dv[1] * 0.5 * (basis.ξ[β] + 1)
                vy = grid.vmin[2] + grid.dv[2] * 0.5 * (basis.ξ[γ] + 1)
                vz = grid.vmin[3] + grid.dv[3] * 0.5 * (basis.ξ[δ] + 1)
                pool.f[β, γ, δ, α, b] = (1.0 + 0.2 * cos(2π * x / 4.0)) * exp(-(vx^2 + vy^2 + vz^2))
            end
        end

        mass0 = compute_total_mass(pool, basis, grid, mgr)

        # 1. Pure spatial streaming: machine-precision mass conservation (< 1e-13)
        fields_pure = deepcopy(fields)
        fields_pure.By .= 0.0; fields_pure.Bz .= 0.0
        grid_pure = PhaseGrid1D3V(grid.xmin, grid.dx, grid.dx_inv, grid.vmin, grid.dv, grid.dv_inv, grid.qm, 0.0)
        imex_ark2_vlasov_step_1d!(pool, fields_pure, basis, grid_pure, mgr; dt = 0.05)
        mass_stream = compute_total_mass(pool, basis, grid_pure, mgr)
        @test isapprox(mass_stream, mass0; atol = 1.0e-13)

        # 2. Magnetized ARS(2,2,2) and ARS(4,4,3) steps: stable and bounded
        dt = 0.05
        imex_ark2_vlasov_step_1d!(pool, fields, basis, grid, mgr; dt = dt)
        mass1 = compute_total_mass(pool, basis, grid, mgr)
        @test isapprox(mass1, mass0; rtol = 0.02)
        @test all(isfinite, pool.f)

        imex_ark3_vlasov_step_1d!(pool, fields, basis, grid, mgr; dt = dt)
        mass2 = compute_total_mass(pool, basis, grid, mgr)
        @test isapprox(mass2, mass0; rtol = 0.05)
        @test all(isfinite, pool.f)

        # 3. Test Coupled Hybrid IMEX step
        imex_ark2_hybrid_step_1d!(pool, fields, basis, grid, mgr; dt = dt, n_sub = 3)
        @test all(isfinite, pool.f)
        @test all(isfinite, fields.By)
        @test all(isfinite, fields.Bz)

        # 4. 2D3V Stepper test
        grid2, pool2, fields2, mgr2 = create_dense_grid_2d3v(
            backend;
            Nx = 2, Ny = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = Float64, FTF = Float64
        )
        pool2.f .= 1.0
        imex_ark2_vlasov_step_2d!(pool2, fields2, basis, grid2, mgr2; dt = 0.02)
        @test all(isfinite, pool2.f)

        imex_ark2_hybrid_step_2d!(pool2, fields2, basis, grid2, mgr2; dt = 0.02, n_sub = 2)
        @test all(isfinite, pool2.f)
    end

    @testset "Super-CFL Gyro-Kinetic Unconditional Stability (Ω_ci Δt >= 10)" begin
        # Test 1: super-CFL factor = 10 (Ω_ci Δt = 10.0)
        res10 = verify_imex_super_cfl_stability_1d(10.0)
        @test res10.is_stable == true
        @test res10.Omega_dt >= 10.0
        @test res10.spatial_mass_err < 1.0e-13
        @test res10.explicit_unstable == true
        @test res10.max_f < 5.0

        # Test 2: super-CFL factor = 20 (Ω_ci Δt = 20.0)
        res20 = verify_imex_super_cfl_stability_1d(20.0)
        @test res20.is_stable == true
        @test res20.Omega_dt >= 20.0
        @test res20.spatial_mass_err < 1.0e-13
        @test res20.explicit_unstable == true
        @test res20.max_f < 5.0
    end

    @testset "Simulation / step! Integration (:imex_ark2)" begin
        # 1. ArgumentError validation guards
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = (1, 1, 1), P = 2, stepper = :imex_ark2)
        @test_throws ArgumentError Simulation(CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (1, 1, 1), stepper = :imex_ark2)
        @test_throws ArgumentError Simulation(CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (1, 1, 1), P = 4, Pv = 2, stepper = :imex_ark2)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = (1, 1, 1), sparse = true, stepper = :imex_ark2)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = (1, 1, 1), low_storage = true, stepper = :imex_ark2)

        # 2. 1D3V end-to-end Simulation / step! with non-uniform wave + strong B
        sim1 = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            Bx = 5.0, Te = 0.5, stepper = :imex_ark2
        )
        @test sim1.config.imex_ws isa IMEXWorkspace
        coords1 = Array(sim1.pool.block_coords)
        for b in 1:sim1.mgr.n_active
            ix, ivx, ivy, ivz = coords1[1, b], coords1[2, b], coords1[3, b], coords1[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = sim1.grid.xmin + sim1.grid.dx * (ix - 1 + 0.5 * (sim1.basis.ξ[α] + 1.0))
                vx = sim1.grid.vmin[1] + sim1.grid.dv[1] * (ivx - 1 + 0.5 * (sim1.basis.ξ[β] + 1.0))
                vy = sim1.grid.vmin[2] + sim1.grid.dv[2] * (ivy - 1 + 0.5 * (sim1.basis.ξ[γ] + 1.0))
                vz = sim1.grid.vmin[3] + sim1.grid.dv[3] * (ivz - 1 + 0.5 * (sim1.basis.ξ[δ] + 1.0))
                sim1.pool.f[β, γ, δ, α, b] = (1.0 + 0.05 * cos(x)) * exp(-(vx^2 + (vy - 0.2)^2 + vz^2))
            end
        end
        sim1.fields.By .= 0.2
        m0_1d = compute_total_mass(sim1.pool, sim1.basis, sim1.grid, sim1.mgr)
        step!(sim1; dt = 0.05, n_sub = 4, apply_limiter = false)
        step!(sim1; dt = 0.05, n_sub = 4, apply_limiter = false)
        m1_1d = compute_total_mass(sim1.pool, sim1.basis, sim1.grid, sim1.mgr)
        @test sim1.step == 2
        @test all(isfinite, sim1.pool.f)
        @test all(isfinite, sim1.fields.By)
        @test isapprox(m1_1d, m0_1d; rtol = 1.0e-2)

        # 3. 2D3V end-to-end Simulation / step! with non-uniform density perturbation
        sim2 = Simulation(
            CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            Bx = 2.0, Te = 0.5, stepper = :imex_ark2
        )
        @test sim2.config.imex_ws isa IMEXWorkspace
        coords2 = Array(sim2.pool.block_coords)
        for b in 1:sim2.mgr.n_active
            ix, iy, ivx, ivy, ivz = coords2[1, b], coords2[2, b], coords2[3, b], coords2[4, b], coords2[5, b]
            for αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = sim2.grid.xmin + sim2.grid.dx * (ix - 1 + 0.5 * (sim2.basis.ξ[αx] + 1.0))
                y = sim2.grid.ymin + sim2.grid.dy * (iy - 1 + 0.5 * (sim2.basis.ξ[αy] + 1.0))
                vx = sim2.grid.vmin[1] + sim2.grid.dv[1] * (ivx - 1 + 0.5 * (sim2.basis.ξ[β] + 1.0))
                vy = sim2.grid.vmin[2] + sim2.grid.dv[2] * (ivy - 1 + 0.5 * (sim2.basis.ξ[γ] + 1.0))
                vz = sim2.grid.vmin[3] + sim2.grid.dv[3] * (ivz - 1 + 0.5 * (sim2.basis.ξ[δ] + 1.0))
                sim2.pool.f[β, γ, δ, αx, αy, b] = (1.0 + 0.05 * cos(x) * cos(y)) * exp(-(vx^2 + vy^2 + vz^2))
            end
        end
        step!(sim2; dt = 0.02, n_sub = 2, apply_limiter = false)
        @test sim2.step == 1
        @test all(isfinite, sim2.pool.f)
        @test all(isfinite, sim2.fields.Bz)
    end
end
