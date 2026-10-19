using BenchmarkTools
using KernelAbstractions
using VlasovDG

# Create top-level benchmark suite for AirspeedVelocity.jl and BenchmarkTools.jl
const SUITE = BenchmarkGroup()

backend = CPU()
FT = Float64
basis = gll_basis4(FT)

# -----------------------------------------------------------------------------
# 1. 1D3V Vlasov Kinetic Core (SSP-RK3 vs Low-Storage RK2)
# -----------------------------------------------------------------------------
SUITE["vlasov_1d"] = BenchmarkGroup()

sim_1d_rk3 = Simulation(
    backend;
    Nx = 16,
    Nv = (8, 8, 8),
    x_bounds = (0.0, 10.0),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    stepper = :ssprk3,
    low_storage = false
)
sim_1d_rk3.pool.f .= 1.0

sim_1d_rk2 = Simulation(
    backend;
    Nx = 16,
    Nv = (8, 8, 8),
    x_bounds = (0.0, 10.0),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    stepper = :lowstorage_rk2,
    low_storage = true
)
sim_1d_rk2.pool.f .= 1.0

SUITE["vlasov_1d"]["ssprk3"] = @benchmarkable step!($sim_1d_rk3; dt = 0.005)
SUITE["vlasov_1d"]["lowstorage_rk2"] = @benchmarkable step!($sim_1d_rk2; dt = 0.005)

# -----------------------------------------------------------------------------
# 2. 2D3V Multi-Dimensional Vlasov Core
# -----------------------------------------------------------------------------
SUITE["vlasov_2d"] = BenchmarkGroup()

sim_2d_rk3 = Simulation(
    backend;
    dim = 2,
    Nx = 4,
    Ny = 4,
    Nv = (4, 4, 4),
    x_bounds = (0.0, 5.0),
    y_bounds = (0.0, 5.0),
    v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
    stepper = :ssprk3,
    low_storage = false
)
sim_2d_rk3.pool.f .= 1.0

sim_2d_rk2 = Simulation(
    backend;
    dim = 2,
    Nx = 4,
    Ny = 4,
    Nv = (4, 4, 4),
    x_bounds = (0.0, 5.0),
    y_bounds = (0.0, 5.0),
    v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
    stepper = :lowstorage_rk2,
    low_storage = true
)
sim_2d_rk2.pool.f .= 1.0

SUITE["vlasov_2d"]["ssprk3"] = @benchmarkable step!($sim_2d_rk3; dt = 0.005)
SUITE["vlasov_2d"]["lowstorage_rk2"] = @benchmarkable step!($sim_2d_rk2; dt = 0.005)

# -----------------------------------------------------------------------------
# 3. Moment Reductions (Atomic Parallel Reductions)
# -----------------------------------------------------------------------------
SUITE["moments"] = BenchmarkGroup()

SUITE["moments"]["1d"] = @benchmarkable compute_moments!(
    $(sim_1d_rk3.fields), $(sim_1d_rk3.pool), $(sim_1d_rk3.basis),
    $(sim_1d_rk3.grid), $(sim_1d_rk3.mgr.n_active)
)

SUITE["moments"]["2d"] = @benchmarkable compute_moments_2d!(
    $(sim_2d_rk3.fields), $(sim_2d_rk3.pool), $(sim_2d_rk3.basis),
    $(sim_2d_rk3.grid), $(sim_2d_rk3.mgr.n_active)
)

# -----------------------------------------------------------------------------
# 4. Field Solvers & Faraday Subcycling
# -----------------------------------------------------------------------------
SUITE["field_solver"] = BenchmarkGroup()

SUITE["field_solver"]["1d_subcycle"] = @benchmarkable solve_fields_subcycled!(
    $(sim_1d_rk3.fields), $(sim_1d_rk3.basis), $(sim_1d_rk3.grid.dx_inv), 0.005;
    n_sub = 5, Te = 0.5, periodic = true
)

SUITE["field_solver"]["2d_glm"] = @benchmarkable solve_fields_2d!(
    $(sim_2d_rk3.fields), $(sim_2d_rk3.basis), $(sim_2d_rk3.grid.dx_inv),
    $(sim_2d_rk3.grid.dy_inv), 0.005, $(sim_2d_rk3.grid);
    n_sub = 5, Te = 0.5, periodic = true
)

# -----------------------------------------------------------------------------
# 5. Dynamic Block-Sparse Pool Operations
# -----------------------------------------------------------------------------
SUITE["sparse_pool"] = BenchmarkGroup()

sim_sp = Simulation(
    backend;
    Nx = 16,
    Nv = (8, 8, 8),
    x_bounds = (0.0, 10.0),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    sparse = true,
    max_blocks_factor = 2
)
sim_sp.pool.f .= 0.05

Nv_sp = (8, 8, 8)
SUITE["sparse_pool"]["activate_halo"] = @benchmarkable activate_halo_blocks!(
    $(sim_sp.pool), $(sim_sp.basis), $(sim_sp.grid), $(sim_sp.mgr), $Nv_sp;
    f_spawn = 1.0e-4, periodic_x = true
)

SUITE["sparse_pool"]["prune_blocks"] = @benchmarkable prune_empty_blocks!(
    $(sim_sp.pool), $(sim_sp.basis), $(sim_sp.grid), $(sim_sp.mgr), $Nv_sp;
    f_prune = 1.0e-6, periodic_x = true
)

# -----------------------------------------------------------------------------
# Standalone CLI Execution Runner
# -----------------------------------------------------------------------------
function run_benchmarks()
    println("="^70)
    println(" Running VlasovDG.jl Benchmark Suite (BenchmarkTools)")
    println("="^70)
    results = run(SUITE, verbose = true)
    println()
    println("Benchmark Summary:")
    for (category, group) in results
        println("  [$category]")
        for (bench_name, trial) in group
            med_time = median(trial).time * 1.0e-6 # ms
            allocs = trial.allocs
            bytes = trial.memory
            println("    $(rpad(bench_name, 18)): $(round(med_time, digits = 3)) ms | $(allocs) allocs ($(bytes) bytes)")
        end
    end
    println("="^70)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmarks()
end
