# ==============================================================================
# Partitioned MPI step timing sweep
#
#   mpiexec -n 2 julia --project=. benchmark/mpi_scaling.jl
#   mpiexec -n 4 julia --project=. benchmark/mpi_scaling.jl
#
# Per rank: NX × 4 × 4 elements, Px = NR decomposition along x.
# For every NX the script measures, on rank 0:
#
#   T_serial  one step on the global grid, single process, no exchange
#   T_step    one step on the local subdomain, deferred wait (overlapped)
#   T_nowait  same, but the wait is issued immediately after the send (no overlap)
#   T_local   same local work with the exchange disabled entirely
#
# Derived: speedup = T_serial / T_step, halo share = (T_step - T_local) / T_step,
# and the overlap gain = T_nowait - T_step.
# ==============================================================================

using LingXiaoBoltz
using KernelAbstractions
using MPI
using Printf

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const NR = MPI.Comm_size(COMM)

const NY, NZ = 4, 4
const NV = (2, 2, 2)
const P = 4
const NSTEPS = 3

function make_sim(global_N, partition)
    return Simulation(
        CPU(); dim = 3, Nx = global_N, Ny = NY, Nz = NZ, Nv = NV,
        x_bounds = (0.0, Float64(global_N)), y_bounds = (0.0, Float64(NY)),
        z_bounds = (0.0, Float64(NZ)),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = P,
        partition = partition
    )
end

function time_steps(sim; halo = nothing)
    bf, wf = halo === nothing ? (nothing, nothing) : halo
    for _ in 1:2
        halo === nothing ? step!(sim; dt = 1.0e-4) :
            step!(sim; dt = 1.0e-4, halo_begin = bf, halo_wait = wf)
    end
    t = @elapsed for _ in 1:NSTEPS
        halo === nothing ? step!(sim; dt = 1.0e-4) :
            step!(sim; dt = 1.0e-4, halo_begin = bf, halo_wait = wf)
    end
    return t / NSTEPS
end

function main()
    @printf("ranks=%d  Ny=Nz=%d  Nv=%s  P=%d\n", NR, NY, string(NV), P)
    @printf(
        "%5s %10s %10s %10s %10s %8s %9s %9s\n",
        "NX", "T_serial", "T_step", "T_nowait", "T_local", "speedup", "halo%", "overlap%"
    )

    for NX in (4, 8, 12)
        part = create_domain_partition_3d(RANK, NR, 1, 1, NX * NR, NY, NZ)
        sim = make_sim(NX * NR, part)
        sim.pool.f .= 0.1 * (RANK + 1)
        ex = create_ghost_exchange(sim.pool; nbr = part.neighbors)

        bf = () -> LingXiaoBoltz.mpi_ghost_exchange_begin!(ex, sim.pool, part, COMM)
        wf = tok -> LingXiaoBoltz.mpi_ghost_exchange_end!(ex, sim.pool, COMM, tok)
        bf_imm = () -> begin
            reqs = LingXiaoBoltz.mpi_ghost_exchange_begin!(ex, sim.pool, part, COMM)
            LingXiaoBoltz.mpi_ghost_exchange_end!(ex, sim.pool, COMM, reqs)
            nothing
        end
        wf_imm = _ -> nothing

        t_step = time_steps(sim; halo = (bf, wf))
        t_nowait = time_steps(sim; halo = (bf_imm, wf_imm))
        t_local = time_steps(sim)
        t_serial = 0.0
        if RANK == 0
            serial = make_sim(NX * NR, nothing)
            serial.pool.f .= 0.1
            t_serial = time_steps(serial)
        end

        if RANK == 0
            @printf(
                "%5d %10.1f %10.1f %10.1f %10.1f %8.2f %9.1f %9.1f\n",
                NX, 1.0e3 * t_serial, 1.0e3 * t_step, 1.0e3 * t_nowait,
                1.0e3 * t_local, t_serial / t_step,
                100.0 * (t_step - t_local) / t_step,
                100.0 * (t_nowait - t_step) / t_nowait
            )
        end
    end
    return nothing
end

main()
