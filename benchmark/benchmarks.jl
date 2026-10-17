using VlasovDG
using KernelAbstractions

function run_microbenchmarks(; Nx = 16, Nv = (16, 16, 16), n_warmup = 2, n_benchmark = 5)
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    println("="^70)
    println(" VlasovDG.jl Microbenchmark Suite")
    println(" Grid: Nx = $Nx, Nv = $Nv (4^4 = 256 GLL nodes per 4D element)")
    total_blocks = Nx * Nv[1] * Nv[2] * Nv[3]
    total_dofs = total_blocks * 256
    println(" Total Elements: $total_blocks | Total DOFs: $total_dofs")
    println("="^70)

    # 1. 3-Register SSP-RK3
    sim_rk3 = Simulation(backend;
        Nx = Nx, Nv = Nv,
        x_bounds = (0.0, 10.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        stepper = :ssprk3,
        low_storage = false
    )
    sim_rk3.pool.f .= 1.0

    # Warmup
    for _ in 1:n_warmup
        step!(sim_rk3; dt = 0.005)
    end

    t0 = time_ns()
    for _ in 1:n_benchmark
        step!(sim_rk3; dt = 0.005)
    end
    t_rk3 = (time_ns() - t0) * 1e-9 / n_benchmark
    dofs_per_sec_rk3 = total_dofs / t_rk3

    # 2. 2-Register Low-Storage SSP-RK2 (Zero RHS Allocation)
    sim_rk2 = Simulation(backend;
        Nx = Nx, Nv = Nv,
        x_bounds = (0.0, 10.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        stepper = :lowstorage_rk2,
        low_storage = true
    )
    sim_rk2.pool.f .= 1.0

    # Warmup
    for _ in 1:n_warmup
        step!(sim_rk2; dt = 0.005)
    end

    t0 = time_ns()
    for _ in 1:n_benchmark
        step!(sim_rk2; dt = 0.005)
    end
    t_rk2 = (time_ns() - t0) * 1e-9 / n_benchmark
    dofs_per_sec_rk2 = total_dofs / t_rk2

    # Memory foot-print comparison
    mem_rk3_bytes = sizeof(sim_rk3.pool.f) + sizeof(sim_rk3.pool.f0) + sizeof(sim_rk3.pool.rhs)
    mem_rk2_bytes = sizeof(sim_rk2.pool.f) + sizeof(sim_rk2.pool.f0) + sizeof(sim_rk2.pool.rhs)

    mem_rk3_mb = mem_rk3_bytes / (1024^2)
    mem_rk2_mb = mem_rk2_bytes / (1024^2)
    mem_reduction = (1.0 - mem_rk2_bytes / mem_rk3_bytes) * 100

    println("Results:")
    println("  [SSP-RK3 (3-Register)]")
    println("    Time per step: $(round(t_rk3 * 1000, digits=2)) ms")
    println("    Throughput:    $(round(dofs_per_sec_rk3 * 1e-6, digits=2)) MDOF/s")
    println("    Memory pool:   $(round(mem_rk3_mb, digits=2)) MB")
    println()
    println("  [Low-Storage SSP-RK2 (2-Register Fused)]")
    println("    Time per step: $(round(t_rk2 * 1000, digits=2)) ms")
    println("    Throughput:    $(round(dofs_per_sec_rk2 * 1e-6, digits=2)) MDOF/s")
    println("    Memory pool:   $(round(mem_rk2_mb, digits=2)) MB")
    println("    Memory Saving: $(round(mem_reduction, digits=1))%")
    println("    Speedup:       $(round(t_rk3 / t_rk2, digits=2))x")
    println("="^70)
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Run a compact benchmark on current machine
    run_microbenchmarks(Nx = 4, Nv = (4, 4, 4))
end
