# ==============================================================================
# MPI ghost-exchange latency vs the overlap window
#
#   mpiexec -n 2 julia --project=. benchmark/mpi_halo_latency.jl
#
# Answers the question left open by §5.2 of the performance docs: is the deferred
# wait worthless because the exchange is *slow*, or because the window is *small*?
#
#   T_exchange  one mpi_ghost_exchange! on the local subdomain
#   T_window    compute_moments_3d! + compute_ohm_electric_field_3d! on the same data
#
# If T_exchange >> T_window, no scheduling change can help; the levers are less
# communication or lower latency.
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

        # exchange alone
        LingXiaoBoltz.mpi_ghost_exchange!(ex, sim.pool, part, COMM)
        MPI.Barrier(COMM)
        t_ex = @elapsed for _ in 1:REPS
            LingXiaoBoltz.mpi_ghost_exchange!(ex, sim.pool, part, COMM)
        end
        t_ex /= REPS

        # moments + Ohm, the intended overlap window
        compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
        compute_ohm_electric_field_3d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv, sim.grid.dz_inv;
            Te = 0.0, eta = 0.0, n_floor = 1.0e-4, periodic = true
        )
        t_w = @elapsed for _ in 1:REPS
            compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
            compute_ohm_electric_field_3d!(
                sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv, sim.grid.dz_inv;
                Te = 0.0, eta = 0.0, n_floor = 1.0e-4, periodic = true
            )
        end
        t_w /= REPS

        if RANK == 0
            @printf(
                "ranks=%d NX=%2d  T_exchange=%7.2f ms  T_window=%7.2f ms  ratio=%.2f\n",
                NR, NX, 1.0e3 * t_ex, 1.0e3 * t_w, t_ex / t_w
            )
        end
    end
    return nothing
end

main()
