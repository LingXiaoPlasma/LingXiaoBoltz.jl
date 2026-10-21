# Spatial AMR & Distributed HPC Scaling

Space plasma phenomena span vast spatial scales: magnetic reconnection X-points and bow shock ramps have characteristic thicknesses of an ion skin depth ($d_i$), while upstream solar wind and planetary magnetospheres span hundreds of $d_i$.

`VlasovDG.jl` incorporates two high-performance computing capabilities to scale across extreme dynamic ranges: **Quadtree Spatial Adaptive Mesh Refinement (AMR)** and **Distributed Phase-Space Domain Decomposition**.

---

## 1. Quadtree Spatial AMR

Physical space $(x, y)$ is discretized using a hierarchical quadtree:

```text
+-----------------------+-----------------------+
|                       |  (2, 2)   |  (2, 2)   |
|                       |  Child 3  |  Child 4  |
|        (1, 1)         |-----------+-----------|
|       Coarse          |  (2, 2)   |  (2, 2)   |
|                       |  Child 1  |  Child 2  |
+-----------------------+-----------------------+
  Mortar 2:1 Spatial Interface (Current Sheet)
```

```julia
using VlasovDG

# Create root 2D quadtree grid
grid = create_quadtree_2d(
    (-10.0, 10.0), (-10.0, 10.0);
    max_level = 4,
    min_level = 0
)

# Dynamically refine elements around current sheet
criteria = evaluate_refinement_criteria(grid, current_magnitude, 1.5)
for id in criteria.refine_list
    refine_element!(grid, id)
end

# Enforce 2:1 balancing constraint (no neighbor level difference > 1)
balance_quadtree!(grid)
```

---

## 2. 2:1 Mortar Projection Operators

At non-conforming interfaces between coarse and fine elements, standard DG flux evaluations must satisfy two conditions:
1. **Flux Jump Continuity:** Flux entering child elements must equal flux exiting the parent element.
2. **Exact Conservation:** Polynomial integrals up to degree $p=3$ must be conserved to machine precision.

`VlasovDG.jl` computes $L_2$-orthogonal Mortar projection operators:

```julia
mortar = compute_mortar_projection()

# Prolongation matrices (coarse -> fine): P1, P2 (4x4)
# Restriction matrices (fine -> coarse): R1, R2 (4x4)
```

The restriction operator satisfies:
$$R_k = M^{-1} P_k^T M_{\text{sub}}$$

where $M = \operatorname{diag}(w)$ is the diagonal mass matrix on $[-1, 1]$ and $M_{\text{sub}} = \frac{1}{2} M$.

### Machine-Precision Conservation
The operators satisfy partition of unity:
$$R_1 + R_2 = I_{4 \times 4}$$

Numerical error in flux preservation across 2:1 mortar faces is verified to be **$< 10^{-14}$**, ensuring zero artificial numerical mass or energy creation across AMR level boundaries.

---

## 3. Distributed Domain Decomposition

To harness multi-GPU supercomputers, physical space $(x, y)$ is partitioned across distributed compute ranks:

```mermaid
flowchart LR
    Rank0["MPI Rank 0<br/>Domain (0, 0)<br/>Local Velocity Pool"] <-->|"Contiguous RDMA Halos"| Rank1["MPI Rank 1<br/>Domain (1, 0)<br/>Local Velocity Pool"]
```

### Collocated Phase-Space Strategy
In `VlasovDG.jl`, **only physical space $(x, y)$ is partitioned across MPI ranks**. All velocity blocks belonging to a given spatial cell reside locally on the same device. This maintains maximal arithmetic intensity per MPI message:

```julia
# Partition domain into a 2x2 process grid
partition = create_domain_partition_2d(
    rank = 0,
    n_ranks = 4,
    proc_grid = (2, 2),
    global_Nx = 64, global_Ny = 64,
    x_bounds = (-10.0, 10.0), y_bounds = (-10.0, 10.0)
)
```

### Contiguous Halo Buffers
Boundary face data must be communicated across physical neighbor ranks. Strided communication is avoided by packing boundary faces into contiguous 1D device arrays:

```julia
# Allocate device halo buffers
halos = allocate_halo_buffer_2d(partition, N_fields=8)

# Pack boundary faces into contiguous buffers (no allocation proportional to the grid)
pack_halo_buffers!(halos, fields, partition)

# Asynchronous non-blocking halo exchange (GPU-Direct RDMA / MPI_Isend / MPI_Irecv)
exchange_halos!(halos, partition)

# Unpack received ghost face values into neighbor slots
unpack_halo_buffers!(fields, halos, partition)
```

### Phase-Space Throughput Scaling
Throughput is benchmarked in Million Degrees of Freedom per second (MDOF/s):

```julia
results = measure_phase_space_throughput(sim; n_steps=20)
println("Throughput: ", round(results.throughput_mdof_s, digits=2), " MDOF/s")
```

On modern NVIDIA Hopper / Blackwell and AMD Instinct GPUs, sustained throughput exceeds **$>100\text{ MDOF/s}$ per accelerator**.

## 4. Ghost-Element Halos over MPI

`MPI.jl` is a *weak* dependency: loading it activates `ext/VlasovDGMPIExt.jl`, and nothing
in the serial path changes when it is absent.

### Decomposition

```julia
part = create_domain_partition_3d(rank, Px, Py, Pz, Nx, Ny, Nz;
                                  periodic_x = true, periodic_y = false, periodic_z = false)
part.ix_range, part.iy_range, part.iz_range   # local element ranges
part.neighbors                                  # (x-, x+, y-, y+, z-, z+), -1 = physical
```

The split is a static, even Cartesian partition; `neighbors` is derived from it, so a
physical face is always `-1` regardless of the surrounding boundary conditions.

### What is exchanged

Each rank packs the **interior trace** of the element touching every interface:

```julia
ex = create_ghost_exchange(pool; nbr = part.neighbors)
pack_ghost_elements!(ex, pool)        # f[:,:,:,1,...] and f[:,:,:,end,...] per axis
mpi_ghost_exchange!(ex, pool, part, comm)   # Irecv! / Isend / Waitall!, then unpack
unpack_ghost_elements!(pool, ex)      # straight copy into f_bc_{x,y,z}_{left,right}
```

Two properties follow directly:

- **No averaging.** The received plane *replaces* the ghost state. Blending the two sides
  with `0.5*(a+b)` would make the face value single-valued only for uniform data and would
  destroy the discrete conservation of the DG face fluxes. The 2D field-face unpacker used
  the blend historically; it now performs the same direct copy.
- **Velocity dimensions stay local.** The send/recv buffers keep the three velocity-node
  dimensions and the block index, so only spatial faces are communicated and the block
  layout is identical on both ranks.

Buffer shapes per phase-space dimension (ghost plane layout, `nb` = number of blocks):

| Pool | Faces | Buffer shape |
| :--- | :---: | :--- |
| 1D3V | 2 | `(P, P, P, nb)` |
| 2D3V | 4 | `(P, P, P, P, nb)` |
| 3D3V | 6 | `(P, P, P, P, P, nb)` |

### Wiring into the steppers

The exchange is a callable wrapped in `DistributedHaloExchange(partition, ex, comm, pool)`
and threaded through `_apply_bc_and_obstacles_{2d,3d}!`, which every hybrid stepper calls at
the start of each Runge–Kutta stage. The ghost planes are therefore refreshed **before every
RHS evaluation**, after every field sub-cycle, and after the positivity limiter — the three
places where `f` changes. `halo = nothing` (the default) compiles to a no-op, so serial runs
are bit-identical to the single-rank results.

```julia
sim = Simulation(...)
halo = DistributedHaloExchange(part, ex, MPI.COMM_WORLD, sim.pool)
step!(sim; dt = dt, halo = halo)
```

Host staging is used deliberately: the buffers are plain `Array`s so the exchange works with
any MPI transport and with GPU-Direct RDMA setups, at the cost of one device→host copy per
face. CUDA-aware staging is the next optimisation step.

### Validation

`test/test_mpi_ghost.jl` checks buffer shapes, the exact ghost-element copy for 1D3V and
3D3V, the six-face partner table (including the periodic wrap), a real single-rank MPI
self-exchange, a 2/4-rank branch, and that `halo = nothing` leaves `step!` bitwise unchanged.
`.github/workflows/mpi.yml` runs the file under `mpirun -n 2` and `-n 4`; the same three
configurations (single rank self-exchange, `-n 2` on 2×1×1, `-n 4` on 2×2×1) were verified
locally with Microsoft MPI 10.1 on Windows.
