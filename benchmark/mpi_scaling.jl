# ==============================================================================
# Phase 12, Milestone 52 — halo cost measurement
#
#   mpiexec -n 2 julia --project=. benchmark/mpi_scaling.jl
#   mpiexec -n 4 julia --project=. benchmark/mpi_scaling.jl
#
# Reports, on rank 0:
#   T_step  — wall time of one serial `step!` on the full 3D3V grid
#   T_halo  — wall time of one `mpi_ghost_exchange!` for the same grid
#   share   — T_halo / T_step, i.e. what fraction of a step the halo costs at that
#             subdomain size
#
# NOTE: `Simulation` does not yet decompose its grid across ranks (the exchange is
# driven manually through `halo_begin` / `halo_wait`), so these are *halo cost*
# numbers, not parallel speedups.  They answer "how large must a subdomain be for
# the halo to be negligible", which is the input the decomposition work needs.
# ==============================================================================

using VlasovDG
using KernelAbstractions
using MPI
using Printf

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const NRANKS = MPI.Comm_size(COMM)

const NX, NY, NZ = 8, 4, 4
const NV = (2, 2, 2)
const P = 4
const NSTEPS = 5
const NHALO = 50

function build()
    return Simulation(
        CPU(); dim = 3, Nx = NX, Ny = NY, Nz = NZ, Nv = NV,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = P
    )
end

function time_step(sim)
    step!(sim; dt = 1.0e-4)
    step!(sim; dt = 1.0e-4)
    t = @elapsed for _ in 1:NSTEPS
        step!(sim; dt = 1.0e-4)
    end
    return t / NSTEPS
end

function time_halo(sim)
    part = create_domain_partition_3d(RANK, NRANKS, 1, 1, NX, NY, NZ)
    ex = create_ghost_exchange(sim.pool; nbr = part.neighbors)
    VlasovDG.mpi_ghost_exchange!(ex, sim.pool, part, COMM)   # warm up
    MPI.Barrier(COMM)
    t = @elapsed for _ in 1:NHALO
        VlasovDG.mpi_ghost_exchange!(ex, sim.pool, part, COMM)
    end
    return t / NHALO
end

function main()
    sim = build()
    sim.pool.f .= 0.1
    t_step = time_step(sim)
    t_halo = time_halo(sim)
    if RANK == 0
        @printf("ranks=%d  grid=%dx%dx%d Nv=%s  P=%d\n", NRANKS, NX, NY, NZ, string(NV), P)
        @printf("  T_step = %.3f ms\n", 1.0e3 * t_step)
        @printf("  T_halo = %.3f ms  (share of a step = %.1f %%)\n",
            1.0e3 * t_halo, 100.0 * t_halo / t_step)
        @printf("  NOTE: whole-grid exchange, not a decomposed subdomain — this is a halo\n")
        @printf("        cost share, not a parallel speedup.  See plan M52b.\n")
    end
    return nothing
end

main()
