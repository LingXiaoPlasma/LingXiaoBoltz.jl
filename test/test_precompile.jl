using Test
using LingXiaoDG
using LingXiaoDG.IMEX
using KernelAbstractions

@testset "Milestone 29: Precompilation Workflow & TTFX Optimization" begin
    backend = CPU()
    FT = Float64

    @testset "1D3V Precompiled Kernel Pathways" begin
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            Bx = 1.0
        )
        basis = gll_basis4(FT)
        pool.f .= 1.0
        fields.By .= 0.5
        fields.Bz .= -0.5

        # Warm up once (KernelAbstractions 0.10 POCLBackend triggers cold-start recompilation
        # on Julia 1.13 before hitting steady-state compiled code), then measure step time.
        ws = create_imex_workspace(pool, fields, basis)
        imex_ark2_hybrid_step_1d!(pool, fields, basis, grid, mgr; dt = 0.01, n_sub = 2, ws = ws)
        t_start = time()
        imex_ark2_hybrid_step_1d!(pool, fields, basis, grid, mgr; dt = 0.01, n_sub = 2, ws = ws)
        step_duration = time() - t_start

        @test all(isfinite, pool.f)
        @test all(isfinite, fields.By)
        @test all(isfinite, fields.Bz)
        @test step_duration < 0.5
    end

    @testset "2D3V Precompiled Kernel Pathways" begin
        grid2, pool2, fields2, mgr2 = create_dense_grid_2d3v(
            backend;
            Nx = 2,
            Ny = 2,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT
        )
        pool2.f .= 1.0
        fields2.Bx .= 1.0
        fields2.By .= 0.5
        fields2.Bz .= -0.5

        basis2 = gll_basis4(FT)
        ssp_rk3_hybrid_step_2d!(pool2, fields2, basis2, grid2, mgr2; dt = 0.01, n_sub = 2)
        t_start = time()
        ssp_rk3_hybrid_step_2d!(pool2, fields2, basis2, grid2, mgr2; dt = 0.01, n_sub = 2)
        step_duration = time() - t_start

        @test all(isfinite, pool2.f)
        @test all(isfinite, fields2.Bx)
        @test step_duration < 0.5
    end

    @testset "3D3V Precompiled Moment Reductions" begin
        grid3, pool3, fields3, mgr3 = create_dense_grid_3d3v(
            backend;
            Nx = 1,
            Ny = 1,
            Nz = 1,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT
        )
        pool3.f .= 1.0
        basis = gll_basis4(FT)
        compute_moments_3d!(fields3, pool3, basis, grid3, mgr3.n_active)
        @test all(isfinite, fields3.n)
        @test maximum(fields3.n) > 0.0
    end

    @testset "Precompiled High-Level Simulation Step" begin
        sim = Simulation(
            backend;
            dim = 1,
            Nx = 2,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            cfl = 0.3
        )
        step!(sim; dt = 0.01)
        t_start = time()
        step!(sim; dt = 0.01)
        sim_step_duration = time() - t_start

        @test sim.step == 2
        @test sim.t > 0.0
        @test sim_step_duration < 0.5
    end
end
