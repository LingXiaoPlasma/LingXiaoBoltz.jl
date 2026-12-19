# ==============================================================================
# Advisory JET type-stability check
#
# This script is intentionally NOT part of `runtests.jl`: KernelAbstractions
# macro expansions produce a large amount of unavoidable JET noise, so the
# check runs as its own non-blocking CI job until a stable allowlist exists.
#
# Run locally with:
#   julia --project -e 'using Pkg; Pkg.add("JET")'
#   julia --project test/jet_check.jl
# ==============================================================================

using LingXiaoBoltz
using LingXiaoBoltz.Grids: KernelAbstractions
using LingXiaoBoltz.CFLAlleviation, LingXiaoBoltz.Collisions, LingXiaoBoltz.Curvilinear, LingXiaoBoltz.IMEX
using JET

# Entry points that must remain inference-clean. Each is called through a
# wrapper with concrete argument types so JET analyses the user-facing path
# rather than an abstract signature.
function _check_simulation_construction(dim::Int, stepper::Symbol)
    extra = stepper === :quasineutral ?
        (;
            Te = 0.25, electron_mass = 1.0 / 1836.0, nu_en = 18.36,
            E0 = (0.0, 0.5, 0.0), collisions = BGKCollisionOperator(nu = 20.0, Tn = 0.25),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        ) : NamedTuple()
    if dim == 1
        return Simulation(
            KernelAbstractions.CPU();
            dim = 1, Nx = 4, Nv = 2, FT = Float64, FTF = Float64, P = 4, stepper = stepper, extra...
        )
    elseif dim == 2
        return Simulation(
            KernelAbstractions.CPU();
            dim = 2, Nx = 2, Ny = 2, Nv = 2, FT = Float64, FTF = Float64, P = 4, stepper = stepper, extra...
        )
    else
        return Simulation(
            KernelAbstractions.CPU();
            dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2, FT = Float64, FTF = Float64, P = 4, stepper = stepper, extra...
        )
    end
end

function _check_step(sim)
    return step!(sim; dt = 1.0e-5)
end

function main()
    report = JET.report_package(LingXiaoBoltz; toplevel_logger = nothing)
    n_reports = length(JET.get_reports(report))
    println("JET reports for LingXiaoBoltz: ", n_reports)

    # 1. Core Simulation step! across 1D/2D/3D and steppers
    for dim in (1, 2, 3), stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2, :quasineutral)
        sim = _check_simulation_construction(dim, stepper)
        if stepper === :quasineutral
            sim.fields.Bz .= 1.0
            colons = ntuple(_ -> Colon(), ndims(sim.pool.f) - 1)
            for b in 1:sim.mgr.n_active
                sim.pool.f[colons..., b] .= 0.05 * (1.0 + 0.1 * sin(sim.pool.block_coords[1, b]))
            end
        end
        JET.@test_opt target_modules = (LingXiaoBoltz,) _check_step(sim)
    end

    # 2. Core helpers & extended modules (with preallocated workspaces)
    sim1 = _check_simulation_construction(1, :ssprk3)
    sim2 = _check_simulation_construction(2, :ssprk3)
    sim3 = _check_simulation_construction(3, :ssprk3)

    JET.@test_opt target_modules = (LingXiaoBoltz,) compute_moments!(sim1.fields, sim1.pool, sim1.basis, sim1.grid, sim1.mgr.n_active)
    JET.@test_opt target_modules = (LingXiaoBoltz,) compute_moments_2d!(sim2.fields, sim2.pool, sim2.basis, sim2.grid, sim2.mgr.n_active)
    JET.@test_opt target_modules = (LingXiaoBoltz,) compute_moments_3d!(sim3.fields, sim3.pool, sim3.basis, sim3.grid, sim3.mgr.n_active)

    JET.@test_opt target_modules = (LingXiaoBoltz,) solve_fields_subcycled!(sim1.fields, sim1.basis, sim1.grid.dx_inv, 1.0e-4; n_sub = 2, work = sim1.work)
    JET.@test_opt target_modules = (LingXiaoBoltz,) solve_fields_subcycled_2d!(sim2.fields, sim2.basis, sim2.grid, 1.0e-4; n_sub = 2, work = sim2.work)
    JET.@test_opt target_modules = (LingXiaoBoltz,) solve_fields_subcycled_3d!(sim3.fields, sim3.basis, sim3.grid, 1.0e-4; n_sub = 2, work = sim3.work)

    ps1 = Float64[]
    ps2 = PoissonSolver2D(sim2.fields, sim2.grid, sim2.basis)
    ps3 = PoissonSolver3D(sim3.fields, sim3.grid, sim3.basis)
    JET.@test_opt target_modules = (LingXiaoBoltz,) solve_poisson_1d!(sim1.fields.Ex, sim1.fields.n, sim1.grid.dx_inv, sim1.basis)
    JET.@test_opt target_modules = (LingXiaoBoltz,) solve_poisson_2d!(sim2.fields, ps2, sim2.basis, sim2.grid)
    JET.@test_opt target_modules = (LingXiaoBoltz,) solve_poisson_3d!(sim3.fields, ps3, sim3.basis, sim3.grid)

    dop = DoughertyCollisionOperator(nu = 0.5, conservative = true)
    JET.@test_opt target_modules = (LingXiaoBoltz,) dougherty_collision_step!(sim1.pool, sim1.basis, sim1.grid, sim1.mgr, 1.0e-4; op = dop, work = sim1.work)
    bop = BGKCollisionOperator(nu = 20.0, Tn = 0.25)
    JET.@test_opt target_modules = (LingXiaoBoltz,) bgk_collision_step!(sim1.pool, sim1.basis, sim1.grid, sim1.mgr, 1.0e-4; op = bop, work = sim1.work)
    JET.@test_opt target_modules = (LingXiaoBoltz,) bgk_collision_step!(sim2.pool, sim2.basis, sim2.grid, sim2.mgr, 1.0e-4; op = bop, work = sim2.work)
    JET.@test_opt target_modules = (LingXiaoBoltz,) bgk_collision_step!(sim3.pool, sim3.basis, sim3.grid, sim3.mgr, 1.0e-4; op = bop, work = sim3.work)
    JET.@test_opt target_modules = (LingXiaoBoltz,) boris_strang_step_1d!(sim1.pool, sim1.fields, sim1.basis, sim1.grid, sim1.mgr; dt = 1.0e-4, work = sim1.work)

    sim2_boris = Simulation(KernelAbstractions.CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2, FT = Float64, FTF = Float64, P = 4, stepper = :boris_strang)
    JET.@test_opt target_modules = (LingXiaoBoltz,) _check_step(sim2_boris)

    sim2_iner = Simulation(KernelAbstractions.CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2, FT = Float64, FTF = Float64, P = 4, Te = 0.5, electron_model = :inertial, electron_mass = 0.01)
    JET.@test_opt target_modules = (LingXiaoBoltz,) _check_step(sim2_iner)

    ws_imex1 = create_imex_workspace(sim1.pool, sim1.fields, sim1.basis)
    JET.@test_opt target_modules = (LingXiaoBoltz,) imex_ark2_vlasov_step_1d!(sim1.pool, sim1.fields, sim1.basis, sim1.grid, sim1.mgr; dt = 1.0e-4, ws = ws_imex1)

    metrics = compute_curvilinear_metric_2d(AnnularSectorMapping2D(), 2, 2, sim2.basis)
    rhs4 = zeros(4, 4, 2, 2); f4 = ones(4, 4, 2, 2)
    JET.@test_opt target_modules = (LingXiaoBoltz,) curvilinear_vlasov_x_advection_2d!(rhs4, f4, 1.0, -0.5, metrics, sim2.basis)

    return n_reports
end

main()
