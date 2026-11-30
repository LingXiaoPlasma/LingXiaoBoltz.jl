# Distributed MPI

`LingXiaoBoltz.jl` decomposes a 2D or 3D spatial domain over MPI ranks through `MPI.jl`, which is a **weak
dependency**: loading `MPI` activates the extension `LingXiaoBoltzMPIExt`, and not loading it leaves
every distributed code path a compile-time no-op. The serial result is bitwise unchanged either way.

This page is the how-to. The design rationale and the measured numbers are in
[Performance](performance.md) §5.2.

> [!NOTE]
> Supported and verified: **1, 2 and 4 ranks** with a static Cartesian decomposition
> (`test/test_mpi_ghost.jl`, CI job `mpi.yml`). Deferred: device-side staging, uneven splits, and any
> claim that overlap improves throughput (§5).

## 1. Setup

```julia
using MPI
using LingXiaoBoltz

MPI.Initialized() || MPI.Init()
comm   = MPI.COMM_WORLD
rank   = MPI.Comm_rank(comm)
nranks = MPI.Comm_size(comm)
```

Without `using MPI` the same script runs serially on the full domain. That is the recommended
development workflow: get the physics right on one process, then decompose.

## 2. Partitioning

A partition is a static, even Cartesian block (`DomainPartition2D` or `DomainPartition3D`). It stores
the **local** element ranges and the neighbor table ordered `(x-, x+, y-, y+)` in 2D or
`(x-, x+, y-, y+, z-, z+)` in 3D, with `-1` marking a physical face.

```julia
part2d = create_domain_partition_2d(rank, nranks, 1, global_Nx, NY)
part   = create_domain_partition_3d(rank, nranks, 1, 1, global_Nx, NY, NZ)
part.ix_range        # 1:2 on rank 0 of 2, 3:4 on rank 1 of 2, ...
part.neighbors       # six entries in 3D (four in 2D), -1 = physical face
```

`create_domain_partition_2d(rank, Px, Py, Nx, Ny; periodic_x, periodic_y)` and
`create_domain_partition_3d(rank, Px, Py, Pz, Nx, Ny, Nz; periodic_x, periodic_y, periodic_z)`
decompose the *global* grid into `Px × Py` or `Px × Py × Pz` blocks; `rank` indexes them in
column-major order.

Passing the partition to `Simulation` allocates **only the local subdomain**:

```julia
sim = Simulation(
    CPU(); dim = 3, Nx = global_Nx, Ny = NY, Nz = NZ, Nv = (2, 2, 2),
    x_bounds = (0.0, Float64(global_Nx)),
    y_bounds = (0.0, Float64(NY)),
    z_bounds = (0.0, Float64(NZ)),
    v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
    P = 4,
    partition = part          # local allocation + shifted origin
)
size(sim.fields.n, 4)         # == length(part.ix_range), not global_Nx
```

The element size `dx` stays the **global** one and `grid.xmin` is shifted to the local subdomain
origin, so a partition covering the whole domain reproduces the undecomposed grid exactly
(guarded by `test/reference_fingerprints.jl`).

## 3. What is exchanged

The DG face flux needs the neighbour's **interior trace**, not an averaged face value:

$$
u^{\text{ext}}_F = u^-_{\text{neighbour}},
\qquad
\mathcal F^\ast(u^-, u^+) = \mathcal F^\ast\bigl(u^-,\, u^{\text{ext}}_F\bigr)
$$

Each rank packs the boundary-adjacent nodal plane of the elements touching an interface and unpacks
what arrives into its own `f_bc_*` ghost planes. There is no `0.5*(a+b)` blend anywhere: averaging two
traces halves the upwind dissipation and breaks single-valuedness at the interface.

```julia
ex = create_ghost_exchange(sim.pool; nbr = part.neighbors)
```

`GhostExchange` holds the send/receive buffers and the per-face block lists;
`pack_ghost_elements!(ex, pool)` and `unpack_ghost_elements!(pool, ex)` are its two halves if you
need to drive them by hand.

## 4. The token API

`step!` accepts **two explicit keywords**, never a stateful callable:

```julia
halo_begin = ()  -> LingXiaoBoltz.mpi_ghost_exchange_begin!(ex, sim.pool, part, comm)
halo_wait  = tok -> LingXiaoBoltz.mpi_ghost_exchange_end!(ex, sim.pool, comm, tok)

step!(sim; dt = 1.0e-4, halo_begin = halo_begin, halo_wait = halo_wait)
```

`halo_begin` returns the `MPI.Request` vector; `halo_wait` consumes it. The token is threaded through
the stepper, so **a forgotten wait does not compile** — that is the entire point of the design. A
mutable session object or a closure over a `Ref` would hide exactly the staleness this API makes
explicit.

Where the two calls land inside a step:

```
step!
 ├─ _apply_bc_and_obstacles_3d!(...; halo_begin)   # post Isend/Irecv, no wait
 ├─ compute_moments_3d!                            # needs f only
 ├─ compute_ohm_electric_field_3d!                 # needs moments only
 ├─ _apply_halo!(halo_wait)                        # Waitall! + unpack
 └─ vlasov_dg_stage_update_3d!                     # first user of the ghost planes
```

> [!WARNING]
> The deferred wait is a **correctness** structure, not a performance feature. The measured gain is
> −6.5 % … +0.4 % (i.e. nothing): the exchange costs 2.4× the overlap window, and four exchanges per
> step put ≈52 ms of communication against a ≈22 ms window. Do not add it expecting a speedup.

Both keywords default to `nothing`, which is a compile-time no-op:

```julia
step!(sim)                          # serial-equivalent, bitwise identical
```

A face is either inter-rank or physical, never both: `partition.neighbors[i] == -1` sends that face
to `DomainBoundaries3D` ([3D Space Physics & Obstacles](space_physics_obstacles.md)), and any other
value goes to the ghost exchange.

## 5. Launching

```bash
# single rank (development)
julia --project examples/demo_mpi_partition_3d.jl

# two ranks
mpiexec -n 2 julia --project examples/demo_mpi_partition_3d.jl

# four ranks
mpiexec -n 4 julia --project examples/demo_mpi_partition_3d.jl
```

`examples/demo_mpi_partition_3d.jl` handles all three modes: it detects a missing `MPI.jl` and falls
back to a serial run, prints each rank's local range, asserts local mass conservation, and reduces the
global mass with `global_reduce`.

Diagnostics that integrate over the domain must be reduced:

```julia
local_mass  = compute_total_mass(sim.fields, sim.basis, sim.grid)
global_mass = global_reduce(local_mass, comm)      # MPI.Allreduce(+)
```

`global_reduce(value, nothing)` returns `value`, so the same code runs serially; it also maps over
arrays and named tuples.

## 6. Limitations

| Limitation | Status |
| :--- | :--- |
| Uneven splits (`Nx % Px != 0`) | **Not supported.** The compressed face buffers assume equal block counts; an uneven split mismatches the message size. Keep the global count divisible by the process count. |
| Dynamic load balancing | Not implemented; the decomposition is static. |
| CUDA-aware MPI | Not implemented (blocked with the CUDA backend — [Support Matrix](support_matrix.md) §2). All exchange is host-staged. |
| Device-side pack/unpack | Not implemented; the host gather dominates the exchange cost (≈70 %, pack alone ≈57 %). |
| VTK output | Parallel `.pvtr` + per-rank `.vtr` rectilinear files are supported (`write_vtk_fields` / `write_pvtr_fields`). |
| Reconstructed-once-per-step ghosts | Would introduce an O(dt) error across SSP-RK stages; **blocked** until an order-of-accuracy study shows no loss. |

None of these affect correctness for the supported configuration; each is a known gap rather than a
silent one.

## 7. Measured behaviour

Do not expect strong scaling. On the reference workstation (Microsoft MPI 10.1, CPU backend, `P = 4`,
1D decomposition):

| Ranks | Best speedup | Halo share |
| :---: | :--- | :--- |
| 2 | 2.23× at `NX = 8` | 19 % |
| 4 | 3.09× at `NX = 4` | 27 % |

The halo share of 17–34 % caps the achievable speedup, and it is dominated by host-side data movement,
not by MPI. Full tables, including the exchange-latency and pack/unpack breakdown, are in
[Performance](performance.md) §5.2 — those numbers are `Source: benchmark/mpi_scaling.jl`.
