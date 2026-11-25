# LingXiaoBoltz.jl Demonstration: 3D domain partition with MPI ghost exchange
#
# Physics: none — this is a 3D3V configuration with a piecewise-constant
# distribution function per rank, run to exercise the distributed machinery:
#
#   1. `create_domain_partition_3d` carves a static Cartesian block out of the
#      global grid;
#   2. `Simulation(...; partition = part)` allocates *only* that block;
#   3. the six neighbours are exchanged as ghost-element interior traces (not
#      averaged face values) through the `halo_begin` / `halo_wait` token pair;
#   4. diagnostics are reduced across ranks with `global_reduce`.
#
# The script runs in three modes:
#   * `mpiexec -n 2 julia --project examples/demo_mpi_partition_3d.jl`  (distributed)
#   * `julia --project examples/demo_mpi_partition_3d.jl`               (single rank, MPI loaded)
#   * no MPI.jl installed                                               (serial fallback)
#
# Smoke: LINGXIAODG_EXAMPLE_STEPS=2 julia --project examples/demo_mpi_partition_3d.jl

using LingXiaoBoltz
using KernelAbstractions
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

const HAS_MPI = try
    @eval import MPI
    true
catch err
    @warn "MPI.jl not available; running the serial fallback" exception = err
    false
end

const NV = (2, 2, 2)
const P_NODES = 4
const NY, NZ = 2, 2

"""
    make_sim(global_Nx, partition)

3D3V simulation. With `partition === nothing` the whole domain is allocated locally
and no exchange happens; otherwise only the local block is allocated.
"""
function make_sim(global_Nx, partition)
    return Simulation(
        CPU(); dim = 3, Nx = global_Nx, Ny = NY, Nz = NZ, Nv = NV,
        x_bounds = (0.0, Float64(global_Nx)),
        y_bounds = (0.0, Float64(NY)),
        z_bounds = (0.0, Float64(NZ)),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        P = P_NODES,
        partition = partition
    )
end

function run_serial()
    print_header("Serial fallback (no MPI.jl): full domain on one process")
    global_Nx = 4
    sim = make_sim(global_Nx, nothing)
    sim.pool.f .= 0.1
    step!(sim; dt = 1.0e-4)                      # populates the moment arrays
    mass0 = compute_total_mass(sim.fields, sim.basis, sim.grid)
    for _ in 1:example_steps(2)
        step!(sim; dt = 1.0e-4)
    end
    mass1 = compute_total_mass(sim.fields, sim.basis, sim.grid)
    @printf(
        "local elements: %d x %d x %d\n", size(sim.fields.n, 3), size(sim.fields.n, 4),
        size(sim.fields.n, 5)
    )
    @printf(
        "mass: %.12e -> %.12e  (drift %.2e)\n", mass0, mass1,
        abs(mass1 - mass0) / abs(mass0)
    )
    println()
    return println("Install MPI.jl and rerun under `mpiexec -n 2` to exercise the exchange.")
end

function run_distributed()
    MPI.Initialized() || MPI.Init()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    print_header("Distributed run: $(nranks) rank(s), 1D decomposition along x")

    global_Nx = 2 * nranks
    part = create_domain_partition_3d(rank, nranks, 1, 1, global_Nx, NY, NZ)
    sim = make_sim(global_Nx, part)
    sim.pool.f .= 0.1 * (rank + 1)          # distinct data per rank, to see it move

    # One GhostExchange object, reused every step; the neighbour table comes from
    # the partition, with -1 marking a physical face.
    ex = create_ghost_exchange(sim.pool; nbr = part.neighbors)
    halo_begin = () -> LingXiaoBoltz.mpi_ghost_exchange_begin!(ex, sim.pool, part, comm)
    halo_wait = tok -> LingXiaoBoltz.mpi_ghost_exchange_end!(ex, sim.pool, comm, tok)

    # One warm-up step: `fields.n` is populated by the moment reduction inside step!,
    # so a mass computed before it would read the uninitialised array.
    step!(sim; dt = 1.0e-4, halo_begin = halo_begin, halo_wait = halo_wait)
    local_mass0 = compute_total_mass(sim.fields, sim.basis, sim.grid)
    for _ in 1:example_steps(2)
        step!(sim; dt = 1.0e-4, halo_begin = halo_begin, halo_wait = halo_wait)
    end
    local_mass1 = compute_total_mass(sim.fields, sim.basis, sim.grid)

    global_mass = global_reduce(local_mass1, comm)
    drift = abs(local_mass1 - local_mass0) / abs(local_mass0)

    if rank == 0
        @printf("global elements : %d x %d x %d\n", global_Nx, NY, NZ)
        @printf("halo exchange   : 6 faces, neighbour table %s\n", string(part.neighbors))
    end
    println(
        @sprintf(
            "rank %d: local x-range %s, mass drift %.2e",
            rank, string(part.ix_range), drift
        )
    )
    MPI.Barrier(comm)
    rank == 0 && @printf("global mass (reduced over ranks): %.12e\n", global_mass)

    # Every rank must conserve its own mass: the exchange moves ghost values only,
    # and the conservative DG form leaves the interior integrals untouched.
    @assert drift < 1.0e-10 "local mass is not conserved on rank $rank"
    @assert isfinite(global_mass) "the global reduction produced a non-finite mass"

    println()
    println("The serial path (`partition = nothing`) is bitwise unchanged by this code;")
    println("see docs/src/distributed_mpi.md for the exchange semantics and the measured")
    return println("halo share.")
end

function main()
    return if HAS_MPI
        run_distributed()
    else
        run_serial()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
