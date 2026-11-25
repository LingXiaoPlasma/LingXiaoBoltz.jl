# ==============================================================================
# Split MPI ghost-exchange cost into pack / MPI / unpack
#
#   mpiexec -n 2 julia --project=. benchmark/mpi_pack_split.jl
#
# `mpi_ghost_exchange!` = pack + Isend/Irecv + Waitall + unpack.  Only the middle
# term can overlap with computation; if pack/unpack dominate, the fix is to move
# less data rather than to schedule better.
# ==============================================================================

using LingXiaoBoltz
using KernelAbstractions
using MPI
using Printf

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const NR = MPI.Comm_size(COMM)

const NY, NZ, NV, P = 4, 4, (2, 2, 2), 4
const REPS = 20

function main()
    @printf("ranks=%d  Ny=Nz=%d  Nv=%s  P=%d\n", NR, NY, string(NV), P)
    @printf(
        "%5s %11s %11s %11s %11s %7s\n",
        "NX", "T_full", "T_pack", "T_unpack", "T_mpi", "mpi%"
    )

    for NX in (4, 8)
        part = create_domain_partition_3d(RANK, NR, 1, 1, NX * NR, NY, NZ)
        sim = Simulation(
            CPU(); dim = 3, Nx = NX * NR, Ny = NY, Nz = NZ, Nv = NV,
            x_bounds = (0.0, Float64(NX * NR)), y_bounds = (0.0, Float64(NY)),
            z_bounds = (0.0, Float64(NZ)),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = P,
            partition = part
        )
        sim.pool.f .= 0.1 * (RANK + 1)
        ex = create_ghost_exchange(sim.pool; nbr = part.neighbors)

        LingXiaoBoltz.mpi_ghost_exchange!(ex, sim.pool, part, COMM)
        MPI.Barrier(COMM)
        t_full = @elapsed for _ in 1:REPS
            LingXiaoBoltz.mpi_ghost_exchange!(ex, sim.pool, part, COMM)
        end

        t_pack = @elapsed for _ in 1:REPS
            LingXiaoBoltz.pack_ghost_elements!(ex, sim.pool)
        end

        LingXiaoBoltz.mpi_ghost_exchange!(ex, sim.pool, part, COMM)
        t_unpack = @elapsed for _ in 1:REPS
            LingXiaoBoltz.unpack_ghost_elements!(sim.pool, ex)
        end

        t_full /= REPS
        t_pack /= REPS
        t_unpack /= REPS
        t_mpi = max(0.0, t_full - t_pack - t_unpack)

        if RANK == 0
            @printf(
                "%5d %9.2fms %9.2fms %9.2fms %9.2fms %6.0f%%\n",
                NX, 1.0e3 * t_full, 1.0e3 * t_pack, 1.0e3 * t_unpack,
                1.0e3 * t_mpi, 100.0 * t_mpi / t_full
            )
        end
    end
    return nothing
end

main()
