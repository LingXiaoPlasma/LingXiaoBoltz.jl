# Precompile workloads for LingXiaoBoltz.jl via PrecompileTools.jl
# Automatically precompiles core phase-space kernels and stepping pipelines
# during package installation to eliminate JIT compilation latency (TTFX < 0.5s).

using PrecompileTools: @setup_workload, @compile_workload
using KernelAbstractions: CPU

@setup_workload begin
    backend = CPU()
    FT = Float64

    @compile_workload begin
        # 1. 1D3V Core Kinetic & Hybrid Pipeline
        grid1, pool1, fields1, mgr1 = create_dense_grid_1d3v(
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
        pool1.f .= 1.0
        fields1.By .= 0.5
        fields1.Bz .= -0.5

        vlasov_dg_rhs!(pool1, fields1, basis, grid1, mgr1.n_active)
        compute_moments!(fields1, pool1, basis, grid1, mgr1.n_active)
        compute_ohm_electric_field!(fields1, basis, grid1.dx_inv; Te = 0.1, eta = 0.01)
        zhang_shu_limiter!(pool1, basis, mgr1.n_active)
        solve_fields_subcycled!(fields1, basis, grid1.dx_inv, 0.01; n_sub = 2)
        ssp_rk3_hybrid_step!(pool1, fields1, basis, grid1, mgr1; dt = 0.01, n_sub = 2)
        solve_poisson_1d!(fields1.Ex, fields1.n, grid1.dx_inv, basis)

        # IMEX 1D3V steppers (default and zero-alloc IMEXWorkspace path)
        ws_imex1 = create_imex_workspace(pool1, fields1, basis)
        imex_ark2_vlasov_step_1d!(pool1, fields1, basis, grid1, mgr1; dt = 0.01, ws = ws_imex1)
        imex_ark2_hybrid_step_1d!(pool1, fields1, basis, grid1, mgr1; dt = 0.01, n_sub = 2, ws = ws_imex1)

        # 2. 2D3V Core Kinetic & Hybrid Pipeline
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

        vlasov_dg_rhs_2d!(pool2, fields2, basis, grid2, mgr2.n_active)
        compute_moments_2d!(fields2, pool2, basis, grid2, mgr2.n_active)
        compute_ohm_electric_field_2d!(fields2, basis, grid2.dx_inv, grid2.dy_inv; Te = 0.1, eta = 0.01)
        zhang_shu_limiter_2d!(pool2, basis, mgr2.n_active)
        solve_fields_subcycled_2d!(fields2, basis, grid2, 0.01; n_sub = 2)
        ssp_rk3_hybrid_step_2d!(pool2, fields2, basis, grid2, mgr2; dt = 0.01, n_sub = 2)

        # IMEX 2D3V steppers (zero-alloc IMEXWorkspace path)
        ws_imex2 = create_imex_workspace(pool2, fields2, basis)
        imex_ark2_vlasov_step_2d!(pool2, fields2, basis, grid2, mgr2; dt = 0.01, ws = ws_imex2)
        imex_ark2_hybrid_step_2d!(pool2, fields2, basis, grid2, mgr2; dt = 0.01, n_sub = 2, ws = ws_imex2)

        # 3. 3D3V Core Kinetic Reductions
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
        compute_moments_3d!(fields3, pool3, basis, grid3, mgr3.n_active)
        zhang_shu_limiter_3d!(pool3, basis, mgr3.n_active)

        # 4. Simulation Engine Warmup (1-step execution across steppers)
        for stp in (:ssprk3, :lowstorage_rk2)
            sim1 = Simulation(
                backend;
                dim = 1,
                Nx = 2,
                Nv = (1, 1, 1),
                x_bounds = (0.0, 1.0),
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
                FT = FT,
                FTF = FT,
                stepper = stp,
                cfl = 0.3
            )
            step!(sim1; dt = 0.01)

            sim2 = Simulation(
                backend;
                dim = 2,
                Nx = 2,
                Ny = 2,
                Nv = (1, 1, 1),
                x_bounds = (0.0, 1.0),
                y_bounds = (0.0, 1.0),
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
                FT = FT,
                FTF = FT,
                stepper = stp,
                cfl = 0.3
            )
            step!(sim2; dt = 0.01)
        end

        # 5. Minimal 3D3V step warmup
        sim3 = Simulation(
            backend;
            dim = 3,
            Nx = 2,
            Ny = 2,
            Nz = 2,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            stepper = :ssprk3,
            cfl = 0.3
        )
        step!(sim3; dt = 0.01)
    end
end
