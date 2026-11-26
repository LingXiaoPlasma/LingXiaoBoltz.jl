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
end
