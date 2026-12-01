# Computational Performance & Benchmarking

`LingXiaoBoltz.jl` is engineered for high-order kinetic plasma simulations, focusing on arithmetic throughput, low phase-space memory footprint, and steady-state CPU execution with `0 B` host heap allocation independent of grid size and polynomial degree (see [§5](#5-allocation-free-hot-path)).

For the authoritative capability and backend contract, see [Support Matrix](support_matrix.md).

---

## 1. Throughput & Scaling Metrics

In high-order Discontinuous Galerkin (DG) discretizations on tensor-product phase-space meshes, computational throughput is measured in **Millions of Degrees of Freedom per second (MDOF/s)** for a full time step:

$$\text{Throughput} = \frac{N_{\text{blocks,active}} \times N_{\text{DOF/block}}}{\Delta t_{\text{wallclock}}}$$

where:
- $P$ is the number of GLL nodes per dimension and $p = P - 1$ is the polynomial degree. The default is $P = 4$ ($p = 3$); the supported range is $P \in \{2,3,4,5\}$ ([Support Matrix](support_matrix.md) §1).
- For isotropic degree ($P_x = P_v = P$), each phase-space element holds $P^{D_{\text{phase}}}$ DOFs: at $P = 4$, a 1D3V block holds $4^4 = 256$ DOFs, a 2D3V block holds $4^5 = 1{,}024$, and a 3D3V block holds $4^6 = 4{,}096$. At $P = 5$, these grow to $5^4 = 625$, $5^5 = 3{,}125$, and $5^6 = 15{,}625$.
- In 3D3V with decoupled velocity degree $P_v \in \{2, 3, 4\}$ ([§3](#3-block-sparse-phase-space-compression--decoupled-px-pv-velocity-basis)), each block holds $P_x^3 P_v^3$ DOFs ($1{,}728$ at $P_x = 4, P_v = 3$; $512$ at $P_x = 4, P_v = 2$).

---

## 2. Memory Optimization: 2-Register Low-Storage Integrator

For 5D and 6D kinetic simulations, device and host DRAM capacity is often the primary operational bottleneck. `LingXiaoBoltz.jl` implements both a 3-register SSP-RK3 integrator (`:ssprk3`) and a fused 2-register Low-Storage SSP-RK2 integrator (`:lowstorage_rk2`):

```text
SSP-RK3 (:ssprk3):
  Memory: f (state) + f0 (stage base) + rhs (stage register) = 3 registers
  Stages 2 and 3 write the fused update into rhs and copy back, because the
  update reads neighbour nodes of its source and cannot run in place.

Low-storage SSP-RK2 (:lowstorage_rk2):
  Memory: f (state) + f0 (stage base) = 2 registers (pool.rhs = 0 bytes)
  Stage 1 writes f from f0, stage 2 writes f0 from f, then f0 is copied to f.
```

Both integrators evaluate the same fused stage-update kernel:

$$\text{dest} = c_{\text{base}} f_{\text{base}} + c_{\text{src}} f_{\text{src}} + c_{\Delta t} L(f_{\text{src}})$$

so neither materializes a separate intermediate RHS array.

### Memory, cost per step, and time to solution

Low-storage RK2 eliminates one full phase-space register (`pool.rhs` is allocated with length 0), cutting distribution-function memory by **33 %**.

Whether `:lowstorage_rk2` is also *faster* to a fixed physical end time depends on how $\Delta t$ is chosen (`benchmark/stepper_cost.jl`):

| Quantity (`P = 4` unless noted) | SSP-RK3 | LS SSP-RK2 | RK2 / RK3 |
| :--- | ---: | ---: | ---: |
| Vlasov stages per step | 3 | 2 | 0.67 |
| Largest stable `c_cfl` (`compute_vlasov_dt`), `P = 3 / 4 / 5` | 2.51 / 1.93 / 1.59 | 2.00 / 1.54 / 1.26 | 0.80 |
| Coupled 1D3V hybrid step, ms/step | 10.34 | 7.39 | 0.72 |
| Coupled 2D3V hybrid step, ms/step | 110.7 | 78.8 | 0.71 |
| Time to solution, **both at their own stability limit** | | | **0.89–0.90** |
| Time to solution, **same `dt`** (e.g. default `cfl = 0.4`) | | | **0.71–0.72** |

Takeaways:
- At the default `cfl = 0.4` (well below both stability limits), both steppers use the same $\Delta t$ and `:lowstorage_rk2` is **~28 % cheaper** per unit simulated time.
- When each stepper is pushed to its own stability limit, SSP-RK3's 25 % larger stable step recovers most of the per-step difference; `:lowstorage_rk2` remains **~10 % cheaper**.
- Both steppers are **second order** in time when coupled to the electromagnetic fields via Strang splitting ([Numerical Verification](numerical_verification.md) §9), so SSP-RK3's extra stage buys a larger stability region rather than higher coupled temporal order.

*Measurement details:* Linux (WSL2), Julia 1.13.1, 1 thread, KernelAbstractions CPU backend, `Float64`. The stability limit is found by bisection on `c_cfl` requiring $\sum f^2$ to grow by $< 1\%$ over 1000 pure-Vlasov 1D3V periodic steps. Per-step times are medians of 20 coupled hybrid steps on $8 \times 4^3$ (1D3V) and $4^2 \times 4^3$ (2D3V) grids.

---

## 3. Block-Sparse Phase-Space Compression & Decoupled `(Px, Pv)` Velocity Basis

For localized kinetic distributions (solar wind foreshocks, electron beams, lunar wakes, reconnection exhausts), dense velocity grids spend $> 90\%$ of memory on near-zero tail regions ($f < 10^{-7}$), and uniform $P^6$ 3D3V blocks require $4{,}096$ DOFs per block at $P = 4$.

`LingXiaoBoltz.jl` combines four orthogonal memory-reduction layers (`test/test_3d3v_memory.jl`):

1. **Boundary-Only Ghost Buffers & Signed Neighbor Table:**
   - `f_bc_{x,y,z}_{left,right}` is allocated only for boundary blocks (`0` length on periodic axes without MPI exchange; $N_y N_z N_{v_x} N_{v_y} N_{v_z}$ on non-periodic `x` faces, a $32\times$ reduction at $N_x = 32$).
   - `pool.neighbors` uses a signed convention: `nb > 0` for active interior block `nb`, `nb == 0` for an inactive/vacuum neighbor (`zero(FT)`), and `nb < 0` for boundary or MPI ghost slot `k = -nb`.
2. **Mixed-Precision Phase Space (`FT = Float32, FTF = Float64`):**
   - Stores distribution registers (`pool.f`, `pool.f0`, `pool.f_bc_*`) in `Float32` while keeping electromagnetic fields (`Bx, By, Bz, Ex, Ey, Ez, psi`) and moment reductions (`n, ux, uy, uz`) in `Float64`.
3. **1D3V / 2D3V / 3D3V Block-Sparse Velocity Grids (`sparse = true`, `adapt_sparse = true`):**
   - Supported via `create_sparse_grid_1d3v`, `create_sparse_grid_2d3v`, `create_sparse_grid_3d3v`, or `Simulation(...; sparse = true, adapt_sparse = true, adapt_interval = 1, f_spawn = 1e-6, f_prune = 1e-8)`.
   - When `adapt_sparse = true`, `step!` automatically calls [`adapt_sparse_blocks!`](@ref) at the configured `adapt_interval` (activating adjacent blocks across all spatial and velocity faces before the step when face traces exceed $f_{\text{spawn}}$, and reclaiming empty blocks whose peak and neighbor peaks fall below $f_{\text{prune}}$ after the step while accumulating pruned mass into `sim.metadata["pruned_mass"]`).
4. **Decoupled 3D3V Nodal GLL Velocity Degree (`Pv`):**
   - In 3D3V, `Simulation(...; P = 4, Pv = 3, sparse = true)` decouples the velocity GLL node count $P_v \in \{2, 3, 4\}$ from the spatial node count $P_x = P$, storing `pool.f` with shape `(Pv, Pv, Pv, Px, Px, Px, max_blocks)`.
   - Reduces per-block storage by $(4/3)^3 \approx 2.37\times$ at $P_v = 3$ ($1{,}728$ DOFs/block) and $(4/2)^3 = 8.0\times$ at $P_v = 2$ ($512$ DOFs/block).

### 3.1 $32^3 \times 8^3$ 3D3V Memory Scaling

For a $32^3$ spatial $\times$ $8^3$ velocity block grid ($16{,}777{,}216$ total blocks, 6 non-periodic faces):

| Configuration | Precision & Stepper | Active Ratio | Total Memory (GiB) | Compression vs Baseline | Fits in 32 GB RAM / 12 GB GPU? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **0. Dense Uncompressed Baseline (`f, f0, rhs` + 6D `f_bc_*`)** | `Float64`, `:ssprk3` | $100\%$ | **$2{,}305.12\text{ GiB}$** | $1.0\times$ | No / No |
| **1. Compact Boundary Buffers + Mixed Precision + RK2** | `Float32`, `:lowstorage_rk2` | $100\%$ | **$525.12\text{ GiB}$** | $4.4\times$ | No / No |
| **2. + Block-Sparse `(Px=4, Pv=4)`** | `Float32`, `:lowstorage_rk2` | $8\%$ / $4\%$ | **$44.14\text{ GiB}$ / $22.07\text{ GiB}$** | $52.2\times$ / $104.4\times$ | At $4\%$ / No |
| **3. + Decoupled `(Px=4, Pv=3)`** | `Float32`, `:lowstorage_rk2` | $8\%$ / $4\%$ | **$18.67\text{ GiB}$ / $9.34\text{ GiB}$** | **$123.5\times$ / $246.9\times$** | **Yes / Yes (at $4\%$)** |
| **4. + Decoupled `(Px=4, Pv=2)`** | `Float32`, `:lowstorage_rk2` | $8\%$ / $4\%$ | **$5.59\text{ GiB}$ / $2.80\text{ GiB}$** | **$412.2\times$ / $824.4\times$** | **Yes / Yes** |

### 3.2 Measured 3D3V Accuracy & Throughput

Measured on a coupled 3D3V Circularly Polarized Alfvén Wave ($N_x=4, N_y=2, N_z=2, N_v=8^3$, 15 steps, $15.6\%$ active blocks [$1{,}280 / 8{,}192$], `:lowstorage_rk2`, `Float32` phase space / `Float64` fields) and a 3D3V Lunar Wake obstacle flow ($N_x=N_y=N_z=4, N_v=8^3$, 10 steps, $18.8\%$ active blocks [$6{,}144 / 32{,}768$]):

| Configuration | DOFs / Block | Alfvén Wall Time (`ms/step`) | Speedup vs Dense | Mass Drift $|\Delta M|/M_0$ | Alfvén $\text{rel\_err}(B_y)$ | Lunar Wake $\text{rel\_err}(B_z)$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dense `(Px=4, Pv=4)` Reference** | $4{,}096$ | $257.66\text{ ms}$ | $1.00\times$ | $1.29 \times 10^{-8}$ | $0.0$ | $0.0$ |
| **Block-Sparse `(Px=4, Pv=4)`** | $4{,}096$ | **$33.41\text{ ms}$** | **$7.71\times$** | $2.75 \times 10^{-5}$ | $2.22 \times 10^{-5}$ | $1.53 \times 10^{-7}$ |
| **Decoupled `(Px=4, Pv=3)` + Sparse** | $1{,}728$ | **$21.88\text{ ms}$** | **$11.78\times$** | $4.08 \times 10^{-5}$ | $1.26 \times 10^{-2}$ | $6.85 \times 10^{-4}$ |
| **Decoupled `(Px=4, Pv=2)` + Sparse** | $512$ | **$7.95\text{ ms}$** | **$32.41\times$** | $1.23 \times 10^{-4}$ | $2.98 \times 10^{-2}$ | $3.92 \times 10^{-3}$ |

### 3.3 Numerical & Physical Trade-Offs and Configuration Guidelines

While **compact boundary buffers** have **zero numerical cost** (bitwise identical to full-volume buffers), the other three levers introduce tunable trade-offs:

1. **Mixed Precision (`FT = Float32, FTF = Float64`):**
   - *Trade-off:* Single-precision storage sets a machine-epsilon floor of $\epsilon_{\text{f32}} \approx 1.19 \times 10^{-7}$, raising long-time periodic mass drift from $\sim 10^{-14}$ to $\sim 10^{-6}\text{--}10^{-5}$.
   - *Guidance:* Negligible for nonlinear space-plasma problems (shocks, wakes, magnetospheres, reconnection) where $\delta f / f_0 \sim 10^{-2}\text{--}1$; use `Float64` for small-amplitude linear dispersion or echo studies with $\delta f / f_0 \lesssim 10^{-6}$.
2. **Block Sparsity (`sparse = true`):**
   - *Trade-off:* Blocks with $\max |f| < f_{\text{prune}}$ are omitted, truncating the extreme Maxwellian wings ($v \gtrsim 3.5\,v_{\text{th}}$) at the threshold level ($\sim 10^{-5}$ in mass and higher moments). Specular conducting walls and Boris rotation use an $O(\log N_{\text{active}})$ binary search (`_lookup_block_3d`) when `n_active < total_dense_blocks`.
   - *Guidance:* Set $f_{\text{spawn}}$ and $f_{\text{prune}}$ below any tenuous suprathermal beam density (e.g., $10^{-8}\text{--}10^{-7}$) so foreshock beams are not clipped.
3. **Decoupled Velocity Degree (`Pv < Px`):**
   - *Quadrature exactness:* $P_v$-node GLL quadrature is exact up to polynomial degree $2 P_v - 3$ (degree **5** for $P_v = 4$, **3** for $P_v = 3$, **1** for $P_v = 2$). Discrete density is normalized to machine precision by `seed_maxwellian_blocks_3d!` and `InflowBoundary`, but higher moments ($\mathbf{u}, \mathsf{P}$) incur quadrature error if $v_{\text{th}} \lesssim \Delta v$.
   - *Velocity-space dissipation:* Lower $p_v = P_v - 1$ increases upwind numerical dissipation across velocity-block faces, smoothing fine velocity-space filamentation (Landau phase mixing, sharp loss cones, high cyclotron harmonics) unless $N_v$ is increased.

| Physics Regime / Goal | Recommended Configuration | Memory at $32^3 \times 8^3$ | Rationale |
| :--- | :--- | :--- | :--- |
| **Linear dispersion, Landau damping, cyclotron resonances, fine filamentation** | `P = 4, Pv = 4, sparse = true` (`Float64` or `Float32`) | $22\text{--}44\text{ GiB}$ (`Float32`) | Preserves 4th-order ($p_v = 3$) velocity accuracy and degree-5 GLL quadrature with $50\times\text{--}100\times$ compression. |
| **3D global magnetosphere, lunar wake, or bow shock on a workstation** | `P = 4, Pv = 3, sparse = true, FT = Float32` | **$9.3\text{--}18.7\text{ GiB}$** | Retains quadratic ($p_v = 2$, Simpson-exact) velocity profiles; captures wake fields to $< 0.1\%\text{--}3\%$ at $\sim 12\times$ speedup vs dense. |
| **Fast 3D exploratory runs or 12 GB GPU memory budget** | `P = 4, Pv = 2, sparse = true, FT = Float32` (with $v_{\text{th}} \ge \Delta v$) | **$2.8\text{--}5.6\text{ GiB}$** | $412\times\text{--}824\times$ memory reduction and $\sim 32\times$ speedup; best when the thermal core spans $\ge 2$ velocity blocks per axis. |

---

## 4. Continuous Benchmarking with `AirspeedVelocity.jl`

Performance benchmarks live under `benchmark/` and are tracked on pull requests via `.github/workflows/benchmarks.yml` using [`BenchmarkTools.jl`](https://github.com/JuliaCI/BenchmarkTools.jl) and [`AirspeedVelocity.jl`](https://github.com/MilesCranmer/AirspeedVelocity.jl).

### Running Microbenchmarks Locally

```bash
julia --project=benchmark benchmark/benchmarks.jl
```

The benchmark suite (`SUITE`) covers:
1. **Kinetic DG Core (`["vlasov_1d"]`, `["vlasov_2d"]`):** Coupled 1D3V and 2D3V `step!` for `:ssprk3` and `:lowstorage_rk2`.
2. **Moments (`["moments"]`):** Deterministic block-ordered CPU moment reductions (and barrier-free GPU moment kernels).
3. **Electrodynamics (`["field_solver"]`):** Hyperbolic GLM Faraday field solver and subcycled whistler propagation.
4. **Block-Sparse Lifecycle (`["block_sparse"]`):** Experimental halo activation and block compaction throughput.
5. **3D3V Core (`["3d3v"]`):** Full 6D `step!` at $P = 4$, reported in ms/step and MDOF/s.
6. **Allocation Gate (`["allocations"]`):** Verifies that steady-state `step!` allocates no grid-dependent host memory.
7. **Device (`["device"]`):** 2D3V `step!` on CUDA; skipped when `CUDA.functional()` is false.

---

## 5. Allocation-Free Hot Path

Without workspace pre-allocation (`work = nothing`), every stage of a stepper would allocate field-sized temporaries (`Bx0`, `By0`, `Bz0`, `psi0`, Faraday/GLM derivative scratch, Ohm gradients, and `B_tot` arrays) — roughly **~820 KiB per `step!`** on a $4\times 4\times 4^3$ 2D3V grid.

`Simulation` owns a persistent `StepWorkspace` (`src/core/Workspace.jl`) allocated once on the simulation backend (host `Array`s on CPU, device arrays on CUDA) and threaded through all steppers and field solvers:

```julia
mutable struct StepWorkspace{FT, A, F}
    B_tot::NTuple{3, A}     # total field for Ohm's law (split background field)
    B_old::NTuple{4, A}     # (Bx, By, Bz, psi) snapshots owned by the time steppers
    B_sub::NTuple{4, A}     # snapshots owned by the Faraday subcyclers (distinct from B_old)
    dRHS::NTuple{4, A}      # Faraday/GLM right-hand sides
    d_dx::A; d_dy::A; d_dz::A; d_extra::NTuple{12, A}  # shared SBP derivative slots
    R_raw; coll_bufs; A_solve; J_prev; cgl_pdiv        # lazy collision, inertia, and CGL buffers
    coll_offsets; coll_blocks                          # cached CSR cell map
    poisson_solver; quasineutral_solver                # cached elliptic solvers
end
```

### Measured allocation and throughput (single `step!`, after two warm-up calls)

| Case | Grid | Stepper | Bytes/step | ms/step (1T) | MDOF/s (1T) | ms/step (4T) | MDOF/s (4T) |
|---|---|---|---:|---:|---:|---:|---:|
| 1D3V | $8\times(4,4,4)$ | `:ssprk3` | 0 | 2.30 | 57.0 | 0.74 | 176.9 |
| 1D3V | $8\times(4,4,4)$ | `:lowstorage_rk2` | 0 | 1.65 | 79.6 | 0.59 | 221.6 |
| 1D3V | $8\times(4,4,4)$ | `:poisson_rk2` | 0 | 1.52 | 86.2 | 0.50 | 261.0 |
| 2D3V | $4\times4\times(4,4,4)$ | `:ssprk3` | 0 | 21.12 | 49.6 | 6.12 | 171.2 |
| 2D3V | $4\times4\times(4,4,4)$ | `:lowstorage_rk2` | 0 | 14.16 | 74.1 | 4.19 | 250.0 |
| 2D3V | $8\times8\times(6,6,6)$ | `:ssprk3` | 0 | 317.43 | 44.6 | 112.69 | 125.6 |
| 3D3V | $3^3\times(3,3,3)$ | `:ssprk3` | 0 | 74.29 | 40.2 | 28.43 | 105.0 |
| 3D3V | $3^3\times(3,3,3)$ | `:lowstorage_rk2` | 0 | 51.45 | 58.0 | 19.39 | 154.0 |

*Measurement details:* Windows 11, Julia 1.13.3 (`arrowlake-s`), `Float64`, `P = 4`, native CPU kernels (`Polyester.@batch`, `FastBroadcast.@..`, exact hardware FMA via `@_fma`), 1 and 4 threads, after two warm-up calls. Because the native CPU hot path avoids KernelAbstractions CPU launch overhead and `Threads.@threads` closure allocations, steady-state host heap allocations are **0 bytes** across 1D, 2D, and 3D (single- and multi-threaded).

### 5.1 Grid- and degree-independence (strict `0 B` gate)

Static compile-time `P` specialization, `Polyester.@batch` (`@_cpu_batch`), `FastBroadcast.@..` (`@_fast_bcast!`), and pre-allocated workspaces ensure steady-state CPU allocations remain strictly `0 B` regardless of grid refinement or polynomial degree ($P \in \{2, 3, 4, 5\}$):

| Configuration | coarse grid | grid refined 2× | $P \in \{2,3,4,5\}$ |
| :--- | ---: | ---: | ---: |
| 1D3V (`:ssprk3`, `:lowstorage_rk2`, `:poisson_rk2`) | 0 B | 0 B | 0 B |
| 2D3V (`:ssprk3`, `:lowstorage_rk2`, `:poisson_rk2`) | 0 B | 0 B | 0 B |
| 3D3V (`:ssprk3`, `:lowstorage_rk2`, `:poisson_rk2`) | 0 B | 0 B | 0 B |

**CI enforcement policy** (`test/test_allocations.jl`, `test/test_alloc_scaling.jl`, `test/jet_check.jl`, and `benchmark/benchmarks.jl`):
1. Every coupled `step!` across 1D/2D/3D and `:ssprk3` / `:lowstorage_rk2` / `:poisson_rk2` allocates `0 B` on CPU;
2. Refining every spatial direction $2\times$ keeps allocations at `0 B`;
3. Varying polynomial order $P \in \{2, 3, 4, 5\}$ keeps allocations at `0 B` and passes `JET.@test_opt` inference checks.

### 5.2 Distributed step timing and halo breakdown (2 and 4 ranks)

Measured with Microsoft MPI 10.1 on one workstation (Julia 1.13, Windows, CPU backend), $N_v = (2,2,2)$, $P = 4$, 1D domain decomposition with `NX × 4 × 4` elements per rank (`benchmark/mpi_scaling.jl`). `T_serial` runs the same total element count in one process without halo exchange.

**2 ranks**

| NX | `T_serial` (ms) | `T_step` (ms) | `T_nowait` (ms) | `T_local` (ms) | speedup | halo share | overlap gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 437.7 | 279.2 | 276.6 | 222.5 | 1.57× | 20.3 % | −0.9 % |
| 8 | 1231.5 | 553.0 | 555.0 | 447.3 | 2.23× | 19.1 % | +0.4 % |
| 12 | 1929.0 | 1242.9 | 1204.1 | 904.8 | 1.55× | 27.2 % | −3.2 % |

**4 ranks**

| NX | `T_serial` (ms) | `T_step` (ms) | `T_nowait` (ms) | `T_local` (ms) | speedup | halo share | overlap gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1265.5 | 409.0 | 384.2 | 299.1 | 3.09× | 26.9 % | −6.5 % |
| 8 | 1985.1 | 791.6 | 767.5 | 521.0 | 2.51× | 34.2 % | −3.1 % |
| 12 | 3126.9 | 1057.2 | 1033.5 | 880.6 | 2.96× | 16.7 % | −2.3 % |

Definitions:
- `T_step`: posts `halo_begin` at the start of the stage and calls `halo_wait` after Ohm's law (deferred wait);
- `T_nowait`: calls `halo_wait` immediately after `halo_begin` (no overlap);
- `T_local`: disables halo exchange (compute lower bound);
- $\text{halo share} = (T_{\text{step}} - T_{\text{local}}) / T_{\text{step}}$;
- $\text{overlap gain} = (T_{\text{nowait}} - T_{\text{step}}) / T_{\text{nowait}}$ (positive means deferred wait saves time).

**Key architectural findings:**

1. **Deferred wait is a correctness mechanism, not a performance optimization.** Overlap gain is $-6.5\%$ to $+0.4\%$ (within noise). The `halo_begin`/`halo_wait` token API guarantees at compile time that ghost planes are never read before completion, but does not hide the exchange cost.
2. **Halo share (17–34 %) caps multi-rank speedup** at 1.6–3.1× on 2–4 ranks in this small-subdomain regime. Non-monotonic scaling at larger `NX` on a single workstation reflects shared memory-bandwidth and cache-capacity pressure across ranks.

To isolate the bottleneck, two targeted diagnostics split the exchange cost:

**Exchange time vs. overlap window** (`benchmark/mpi_halo_latency.jl`, 2 ranks, 20 repetitions):

| NX | `T_exchange` (ms) | `T_window` (ms) | ratio |
| ---: | ---: | ---: | ---: |
| 4 | 12.96 | 5.51 | 2.35 |
| 8 | 26.43 | 11.01 | 2.40 |

`T_window` (`compute_moments_3d!` + `compute_ohm_electric_field_3d!`) is the only stage work independent of neighbor halos. Because `T_exchange / T_window ≈ 2.4` stays constant as `NX` doubles, the exchange is **volume-bound**, not latency-bound.

**Pack / unpack / MPI breakdown** (`benchmark/mpi_pack_split.jl`, 2 ranks, 20 repetitions):

| NX | `T_full` (ms) | `T_pack` (ms) | `T_unpack` (ms) | `T_mpi` (ms) | MPI share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12.77 | 7.28 | 1.51 | 3.98 | 31 % |
| 8 | 26.75 | 15.58 | 3.82 | 7.35 | 27 % |

**~70 % of halo exchange time is host-side data movement**, dominated by **face packing (57–58 %)** — gathering six strided face planes out of the 7D `pool.f` array — while MPI transport itself is only 27–31 %. Consequently, the highest-leverage distributed optimizations are (in order):
1. maintain or stage face traces contiguously so packing reduces to `copyto!`;
2. pack/unpack directly on the device with CUDA-aware MPI for multi-GPU runs;
3. increase subdomain volume per rank (reducing the surface-to-volume ratio $S/V \propto 1/N_{\text{local}}$).

---

## 6. Native CPU Kernel Design & Benchmarks

GPU-oriented KernelAbstractions kernels assign one work-item per node with `@localmem` tiles and `@synchronize` barriers. On CPU, that pattern costs ~25 ns/DOF per fused stage. For host `Array`s, `LingXiaoBoltz.jl` dispatches automatically (`_use_native_cpu`) to native CPU kernels designed for cache locality and SIMD execution:

- **Element-loop Vlasov & limiter kernels (`src/kernels/KernelsVlasovCPU.jl`):**
  - Thread across active blocks with `Polyester.@batch` (`@_cpu_batch` in `src/core/TimerUtils.jl`, guarded against nested-batch deadlocks and allocating `0 B`).
  - Keep each block's contiguous velocity fiber in registers/L1 cache as `StaticArrays` vectors (`SVector{Pv, FT}`) for sum-factorized differentiation.
  - Apply deterministic hardware FMA contraction (`@_fma` via `MuladdMacro` mapped to `Base.fma`) so native CPU and KA kernels match **bitwise** for stage updates and positivity limiters across $P \in \{2,3,4,5\}$ (`test/test_cpu_kernels.jl`).
  - Compute moment reductions per block in parallel and accumulate in deterministic block order (independent of thread count; agrees with atomic KA reductions to $\sim 10^{-13}$).
- **Native host field solvers & boundaries:**
  - 1D3V, 2D3V, and 3D3V positivity limiters (`cpu_limiter_{1d,2d,3d}!`), SBP-SAT field derivatives, Ohm's law, the Faraday–GLM subcycler (`FieldKernels.subcycle_host!`), and 1D/2D/3D domain boundary and ghost-plane routines (`src/physics/Boundaries.jl`) all execute native host loops (`@_cpu_batch`, `@_fast_bcast!`, `@_fma`) on `Array`s.
  - Device arrays (`CuArray`, etc.) automatically dispatch to the KernelAbstractions kernels. To force the KA path on the host for parity testing or benchmarking, set `LINGXIAODG_KA_CPU=1` before loading `LingXiaoBoltz`, or set `LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = true` at runtime.

### 6.1 Threading, OpenMP & MPI Thread-Budget Setup

Native host kernels use `Polyester.@batch` (`@_cpu_batch`) across active blocks and elements:

- **Explicit Julia thread budget (`-t <N>`):** Match `-t <N>` to physical cores on single-rank runs (for example, `-t 4` or `-t 8` rather than blind `--threads=auto` on SMT/hybrid CPUs or memory-constrained hosts).
- **Prevent OpenMP/BLAS contention:** Export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` alongside Julia threads when coupling with OpenMP-enabled libraries or BLAS-heavy steps (`IMEX` Krylov/LAPACK) so background C/Fortran thread pools do not compete with `Polyester` workers.
- **MPI + threads budgeting:** Keep `N_ranks × N_julia_threads <= physical_cores` (typically `-t 1` per rank when scaling multiple MPI ranks on a single workstation).
- **Workstation / WSL memory safety:** Avoid concurrent heavy Julia test, benchmark, or precompilation processes, and cap resource usage when needed with `JULIA_NUM_PRECOMPILE_TASKS=2 --heap-size-hint=4G`.

### Native CPU vs. KernelAbstractions CPU Benchmarks

`benchmark/cpu_kernels.jl`, Linux (WSL2), Julia 1.13.1, `Float64`, medians after 3 warm-up calls.

**2D3V ($4 \times 4 \times 4^3$ blocks):**

| Kernel / Step | 1 thread: KA | native | speedup | 8 threads: KA | native | speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fused stage, `P = 3` | 4.39 ms | 1.92 ms | 2.3× | 0.94 ms | 0.62 ms | 1.5× |
| fused stage, `P = 4` | 25.7 ms | 5.27 ms | 4.9× | 3.69 ms | 1.17 ms | 3.2× |
| fused stage, `P = 5` | 81.1 ms | 18.8 ms | 4.3× | 11.6 ms | 3.16 ms | 3.7× |
| moments, `P = 4` | 4.02 ms | 0.71 ms | 5.7× | 0.65 ms | 0.16 ms | 4.0× |
| coupled `step!`, `:ssprk3`, `P = 4` | 108.2 ms | 29.4 ms | 3.7× | 18.2 ms | 7.2 ms | 2.5× |
| coupled `step!`, `:lowstorage_rk2`, `P = 4` | 75.8 ms | 19.9 ms | 3.8× | 12.8 ms | 5.1 ms | 2.5× |

At `P = 4`, the native 2D3V stage update runs at **5.0 ns/DOF** on 1 thread (**1.1 ns/DOF** on 8 threads).

**3D3V ($3^3 \times 3^3$ blocks):**

| Kernel / Step | 1 thread: KA | native | speedup | 8 threads: KA | native | speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fused stage, `P = 3` | 12.2 ms | 5.7 ms | 2.1× | 1.9 ms | 1.2 ms | 1.6× |
| fused stage, `P = 4` | 81.8 ms | 20.7 ms | 3.9× | 11.1 ms | 3.0 ms | 3.8× |
| fused stage, `P = 5` | 333 ms | 94.0 ms | 3.5× | 44.1 ms | 15.5 ms | 2.8× |
| moments, `P = 4` | 7.2 ms | 2.9 ms | 2.5× | 1.4 ms | 0.8 ms | 1.8× |
| coupled `step!`, `:ssprk3`, `P = 4` | 328 ms | 87.7 ms | 3.7× | 52.8 ms | 24.0 ms | 2.2× |
| coupled `step!`, `:lowstorage_rk2`, `P = 4` | 217 ms | 60.9 ms | 3.6× | 37.0 ms | 18.3 ms | 2.0× |

In the native 3D3V `step!` on 1 thread, the fused Vlasov stage update accounts for **62 %** of wall time, moment reductions **17 %**, positivity limiting **7 %**, and field solvers + Ohm's law + boundaries **< 5 %**.

**1D3V ($32 \times 4^3$ blocks):**

| Kernel / Step | 1 thread: KA | native | speedup | 8 threads: KA | native | speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fused stage, `P = 3` | 2.32 ms | 0.84 ms | 2.8× | 0.43 ms | 0.50 ms | 0.9× |
| fused stage, `P = 4` | 5.56 ms | 1.93 ms | 2.9× | 0.98 ms | 0.50 ms | 2.0× |
| fused stage, `P = 5` | 19.6 ms | 5.90 ms | 3.3× | 2.75 ms | 1.13 ms | 2.4× |
| coupled `step!`, `:ssprk3`, `P = 4` | 39.8 ms | 11.5 ms | 3.5× | 7.7 ms | 4.8 ms | 1.6× |
| coupled `step!`, `:lowstorage_rk2`, `P = 4` | 27.8 ms | 8.1 ms | 3.5× | 4.7 ms | 2.2 ms | 2.1× |

At very small problem sizes (1D3V `P = 3` on 8 threads), thread launch overhead matches the kernel compute time.

---

## 7. CUDA Device Kernels (`local-only`)

All GPU kernels are written to be compatible with both KernelAbstractions `0.9` (required by `CUDA.jl` 6) and `0.10`: per-work-item locals are re-derived across `@synchronize` barriers, block indices use `@index(Group, Linear)`, and workgroup sizes stay within CUDA's 1024-thread limit (e.g., the 2D3V moment kernel uses workgroup `(P, P, P, P)` with a loop over `y` so `P = 5` stays at 625 work-items instead of $5^5 = 3{,}125$).

`benchmark/gpu_kernels.jl`, RTX 5070, CUDA.jl 6.4.2, KA 0.9.45, `Float64`:

| Kernel | native CPU (1 thread) | RTX 5070 | speedup |
| :--- | ---: | ---: | ---: |
| 2D3V fused stage, 4096 blocks, `P = 4` (4.2 MDOF) | 20.5 ms | 1.70 ms | 12× |
| 3D3V fused stage, 1728 blocks, `P = 4` (7.1 MDOF) | 45.4 ms | 2.91 ms | 16× |

Device and CPU agree for the stage update, moments, and limiter in 1D/2D/3D at `P = 3, 4, 5` to $\le 1.6 \times 10^{-14}$ relative error.

### 7.1 Coupled `step!` on the device

A full hybrid `step!` runs on `CuArray`s with scalar indexing disallowed:
- SBP-SAT derivatives and generalized Ohm's law (`:isothermal`, `:adiabatic`, and `:pe` closures) execute via device kernels in `src/fields/FieldKernels.jl` using the exact expression order of the host loops (bitwise identical on KA CPU, `test/test_cpu_kernels.jl`).
- The device moment kernel (`moments_device!`) is barrier-free: one work-item per spatial node and block sums its $P^3$ velocity nodes ($\sim 15\times$ faster than a barrier-synchronized threadblock reduction).

After 3–5 coupled steps, device and CPU agree to $\le 3 \times 10^{-14}$ relative error in `f`, `B`, `E`, and `n` across 1D/2D/3D for both `:ssprk3` and `:lowstorage_rk2` (`test/test_gpu_backend.jl`).

`benchmark/gpu_kernels.jl`, coupled `step!` (unfused field stages), `P = 4`, three runs:

| Coupled `step!` (unfused fields) | native CPU (1 thread) | RTX 5070 | speedup |
| :--- | ---: | ---: | ---: |
| 2D3V `:ssprk3`, 4.2 MDOF | 123–128 ms | 15.8–19.2 ms | 7–8× |
| 2D3V `:lowstorage_rk2`, 4.2 MDOF | 84–87 ms | 12.0–17.2 ms | 5–7× |
| 3D3V `:ssprk3`, 7.1 MDOF | 225–235 ms | 21.8–28.0 ms | 8–11× |
| 3D3V `:lowstorage_rk2`, 7.1 MDOF | 155–158 ms | 15.7–20.2 ms | 8–10× |

### 7.2 Fused Faraday subcycle

Unfused SSP-RK3 Faraday subcycles are kernel-launch-bound (~569 launches per 3D step from separate derivative passes and broadcasts). On device arrays, `FieldKernels.subcycle_device!` fuses each subcycle stage into three kernels:
1. Ohm's law with $\mathbf{B}$ and $n$ derivatives evaluated in-kernel;
2. Faraday–GLM right-hand side;
3. SSP-RK3 stage combination for all fields.

The RHS cannot fuse into the final update because it reads neighbor nodes that the update overwrites. On the KA CPU backend, a full subcycle reproduces `subcycle_host!` bitwise.

| Coupled `step!`, `P = 4`, RTX 5070 | unfused | fused | vs native CPU (1 thread) |
| :--- | ---: | ---: | ---: |
| Kernel launches per 3D3V step | 569 | 131 | — |
| 2D3V `:ssprk3`, 4.2 MDOF | 15.8–19.2 ms | 11.5–12.1 ms | 11× |
| 3D3V `:ssprk3`, 7.1 MDOF | 21.8–28.0 ms | 15.9–17.4 ms | 14–15× |
| 3D3V `:lowstorage_rk2`, 7.1 MDOF | 15.7–20.2 ms | 10.7–11.0 ms | 15× |

This corresponds to **~650 MDOF/s** in `Float64` on a single RTX 5070 for coupled 3D3V `:lowstorage_rk2` (and **~415 MDOF/s** for `:ssprk3`).

### 7.3 Domain boundaries and obstacles on the device

1D/2D/3D domain boundaries (`InflowBoundary`, `OutflowBoundary`, `ConductingWallBoundary`) and immersed obstacles (`SphericalObstacle`, `CylindricalObstacle`, `EllipsoidalObstacle`; absorbing particles; conducting or dielectric fields) have device kernels:
- **Isbits descriptors:** boundary and obstacle structs are lowered to `isbits` descriptors before kernel launch.
- **Host scalars:** global scalar reductions (inflow normalization, block counts) are computed once per call on the host.
- **Equivalence:** on KA CPU, every face type and obstacle shape matches host loops bitwise (except the inflow Maxwellian `exp`, which can differ by 1 ulp between math libraries and is checked to `rtol = 1e-14`). On RTX 5070, the 3D lunar-wake setup agrees with CPU to $\le 2 \times 10^{-14}$ after 5 steps (`test/test_gpu_backend.jl`).

### 7.4 Closures and experimental (`exp`) standalone steppers on the device

| Path | Tier | Device implementation | Agreement with CPU (RTX 5070) |
| :--- | :---: | :--- | :--- |
| `:cgl` closure (1D, 2D, 3D) | `✓` | `foreach_node!` | $\le 1.4 \times 10^{-14}$ incl. `Pe_par`, `Pe_perp` |
| `:inertial` closure (1D, 2D, 3D) | `✓` | `foreach_node!` | $\le 8.1 \times 10^{-14}$ |
| LTS hybrid (`LingXiaoBoltz.CFLAlleviation`, 1D/2D) | `exp` | KA Vlasov + field kernels | $\le 9 \times 10^{-16}$ after 3 steps |
| Boris–Strang (`LingXiaoBoltz.CFLAlleviation`, 1D/2D) | `exp` | KA kernels | $\le 2 \times 10^{-15}$ |
| Dougherty collisions (`LingXiaoBoltz.Collisions`, 1D/2D/3D) | `exp` | KA kernels | $\le 6 \times 10^{-16}$ |
| IMEX ARS(2,2,2) hybrid (`LingXiaoBoltz.IMEX`, 1D/2D) | `exp` | per-block GE + Jacobi sweeps | $\le 1.2 \times 10^{-14}$ at `dt = 1e-3` |

`FieldKernels.foreach_node!(f, A)` executes a point-wise body on device or as a native loop on host.

**IMEX implicit velocity stage (`LingXiaoBoltz.IMEX`, `exp`):**
- On the **host**, each spatial node's $P^3 \times P^3$ velocity-block systems are factorized with LAPACK and coupled across velocity blocks by Gauss–Seidel-preconditioned GMRES (`Krylov.jl`, default) or plain Gauss–Seidel (`solver = :gauss_seidel`). Because spatial nodes are independent, Krylov vectors hold only one node's velocity space (`P³ × blocks`).
- On the **device**, each `(spatial node, block)` work-item factorizes its block in private memory via unpivoted Gaussian elimination ($P \le 4$; $P = 5$ throws `ArgumentError`) and iterates block coupling with Jacobi sweeps (accurate for $c_{\Delta t}\Omega \lesssim 0.3$; warns when stopping before `sweep_tol = 1e-14`).

Host Gauss–Seidel vs. preconditioned GMRES (2D, $3 \times 2$ spatial elements, $4^3$ velocity blocks, `P = 4`, vs. converged reference):

| `c_dt` | Gauss–Seidel (30 sweeps): error | time | GMRES (`krylov_rtol = 1e-14`): error | time |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | $1 \times 10^{-15}$ | 0.69 s | $8 \times 10^{-15}$ | 0.44 s |
| 0.3 | $3 \times 10^{-15}$ | 0.91 s | $9 \times 10^{-14}$ | 0.68 s |
| 1 | $2 \times 10^{-7}$ | 1.22 s | $5 \times 10^{-14}$ | 0.97 s |
| 3 | $1 \times 10^{-3}$ | 1.12 s | $3 \times 10^{-14}$ | 1.67 s |
| 10 | $6 \times 10^{-2}$ | 1.22 s | $4 \times 10^{-14}$ | 2.56 s |

Sparse direct LU (SuiteSparse) does not scale in 3V: 27 ms/node at $4^3$ blocks, 0.73 s and 171 MB fill at $8^3$, and 8.6 s and ~1 GB at $12^3$.

**Host-staged device operators:** The cross-species Coulomb collision operator (`LingXiaoBoltz.Collisions`) and `NeutralBGK` stage device distributions to persistent host buffers per evaluation (matching host-only runs to $\le 2 \times 10^{-14}$), and `:quasineutral` requires host arrays.

---

## 8. Estimated Performance for Large-Scale Runs

> [!NOTE]
> The figures in this section are **analytical projections** extrapolated from the measured single-node CPU ([§5](#5-allocation-free-hot-path), [§6](#6-native-cpu-kernel-design--benchmarks)), single-GPU ([§7.2](#72-fused-faraday-subcycle)), and 2–4 rank MPI ([§5.2](#52-distributed-step-timing-and-halo-breakdown-2-and-4-ranks)) benchmarks. They are **not** measured production runs and are intended for memory budgeting and resource planning.

### 8.1 Cost Model

**Phase-space memory footprint:**

$$M_{\text{dist}} = N_{\text{reg}} \times \alpha_{\text{active}} \times N_{\text{spatial}} N_v \times P_x^{D_x} P_v^3 \times \text{sizeof}(\text{FT})$$

where $N_{\text{reg}} = 2$ for `:lowstorage_rk2` ($3$ for `:ssprk3`), $\alpha_{\text{active}} \in (0, 1]$ is the active block fraction, $N_{\text{spatial}} = \prod_{d=1}^{D_x} N_d$, and $N_v = N_{v_x} N_{v_y} N_{v_z}$.
- On non-periodic boundaries, compact face ghost buffers add $\approx (2 D_x / N_{\text{side}})$ of the dense volume per axis (zero on periodic axes without MPI).
- Electromagnetic fields and `StepWorkspace` require $\sim 30 \times P_x^{D_x} N_{\text{spatial}} \times 8\text{ B}$, which is $< 0.2\%$ of $M_{\text{dist}}$ on large 3D3V runs.

**Wall-clock step time and total runtime:**

$$T_{\text{step}} \approx \frac{\text{DOF}_{\text{active}}}{\text{Throughput}_{\text{unit}} \times N_{\text{units}} \times E_{\text{parallel}}}, \qquad T_{\text{total}} = N_{\text{steps}} \times T_{\text{step}}$$

where $\text{DOF}_{\text{active}} = \alpha_{\text{active}} N_{\text{spatial}} N_v P_x^{D_x} P_v^3$, and $N_{\text{steps}} = T_{\text{phys}} / \Delta t_{\text{CFL}}$ is set by the explicit Vlasov CFL ($\Delta t \propto \Delta x / (v_{\max} P_x^2)$ and $\Delta v / (a_{\max} P_v^2)$), while fast whistler waves are handled by Faraday subcycling (`n_sub`).

### 8.2 Anchor Throughputs Used for Projections

| Compute Unit | Precision / Stepper (`P = 4`) | Effective Throughput | Basis |
| :--- | :--- | ---: | :--- |
| **Workstation CPU (4–8 threads)** | `Float64`, `:lowstorage_rk2` | **150–250 MDOF/s** | Measured (§5: 154 MDOF/s 3D3V 4T, 250 MDOF/s 2D3V 4T; §6: 163 MDOF/s 3D3V 8T) |
| **Server CPU rank / socket (16–32 cores)** | `Float32`, `:lowstorage_rk2` | **250–400 MDOF/s** | Projected (~1.5–1.8× bandwidth gain in `Float32` + higher socket memory bandwidth) |
| **Workstation GPU (RTX 5070 class)** | `Float64` / `Float32`, `:lowstorage_rk2` | **0.65 / ~1.0 GDOF/s** | `Float64` measured (§7.2: 650 MDOF/s fused); `Float32` projected (~1.5× bandwidth gain) |
| **Data-center GPU (A100 / H100 class)** | `Float32`, `:lowstorage_rk2` | **~1.5–2.5 GDOF/s** | Projected by HBM bandwidth scaling (~2–3.3 TB/s vs. 672 GB/s on RTX 5070) |
| **Multi-rank MPI efficiency ($E_{\text{parallel}}$)** | 3D3V host-staged halo (`≥ 8³` / rank) | **0.65–0.80** | Extrapolated from §5.2 (17–34 % halo share at small `4³`–`12×4²` subdomains; improves as subdomain volume grows) |

### 8.3 Projected Resource & Wall-Clock Estimates

All scenarios use `:lowstorage_rk2` ($N_{\text{reg}} = 2$). Distribution memory $M_{\text{dist}}$ excludes non-periodic boundary buffers (typically $+5\text{--}10\%$ at $N = 32$ and $+2\text{--}5\%$ at $N = 64$).

| Scenario | Grid (`Nx… × Nv`) | Basis & Sparsity | Active DOFs | $M_{\text{dist}}$ | Target Hardware | Est. `s/step` | Est. Total Wall Time |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| **A1. 2D3V Turbulence / Reconnection (Dense)** | $64^2 \times 8^3$ | `P=4`, 100%, `Float64` | 2.15 GDOF | 32.0 GiB | 1 data-center GPU (or 1 workstation CPU) | ~1.4 s (or ~8.6 s) | **~4 h** (or ~24 h) for 10,000 steps |
| **A2. 2D3V Turbulence / Reconnection (Sparse)** | $64^2 \times 8^3$ | `P=4`, 15%, `Float32` | 0.32 GDOF | 2.4 GiB | 1 workstation GPU (RTX 5070) | ~0.3–0.5 s | **~1–1.5 h** for 10,000 steps |
| **B. 3D3V Lunar Wake / Mini-Magnetosphere** | $32^3 \times 8^3$ | `Px=4, Pv=3`, 8%, `Float32` | 2.32 GDOF | 17.3 GiB (~18.7 GiB w/ BCs) | 1 workstation GPU (24 GB) or 16-core CPU | ~2.3–3.6 s (GPU) / ~9.3 s (CPU) | **~3.2–5.0 h** (GPU) / **~13 h** (CPU) for 5,000 steps |
| **C. 3D3V Global Magnetosphere / Bow Shock** | $64^3 \times 8^3$ | `Px=4, Pv=3`, 6%, `Float32` | 13.9 GDOF | 103.7 GiB (~1.6 GiB/rank) | 64 CPU MPI ranks ($E \approx 0.70$, ~11–18 GDOF/s agg.) | ~0.8–1.3 s | **~1.1–1.8 h** for 5,000 steps |
| **D. 3D3V High-Fidelity Kinetic Turbulence** | $64^3 \times 8^3$ | `Px=4, Pv=4`, 10%, `Float32` | 55.0 GDOF | 409.6 GiB (~6.4 GiB/rank) | 64 CPU MPI ranks (or 16–32 data-center GPUs*) | ~3.1–5.0 s (CPU) / ~1.6–3.3 s (GPU*) | **~4.3–7.0 h** (CPU) / **~2.2–4.5 h** (GPU*) for 5,000 steps |

*\*Multi-GPU estimates for Scenario D assume GPU-aware MPI transport across nodes (`gpu_aware_mpi = true` in `GhostExchange`); single-node device face packing is already implemented (see §8.4).*

### 8.4 Practical Bottlenecks & Scaling Readiness

Before running production 3D3V jobs at Scenarios C–D scale, account for these current implementation boundaries ([Support Matrix](support_matrix.md) §6):

1. **Dynamic block sparsity (`adapt_sparse = true`):** Pass `adapt_sparse = true` to `Simulation(...; sparse = true)` to automatically activate halo blocks and prune vacated blocks inside `step!` on a configurable `adapt_interval`, budgeting `max_blocks` with 20–50 % headroom for strong shocks or reconnection exhausts (not yet supported with distributed MPI `partition`).
2. **MPI face packing:** On CPU clusters, keep local subdomains at least $8^3$ spatial elements per rank so the surface-to-volume ratio limits halo overhead to $\lesssim 20\%$. On multi-GPU runs, `GhostExchange` packs and unpacks faces directly on device via `dev_send`/`dev_recv` and supports `gpu_aware_mpi = false | true | :auto` (host-staged MPI transfers when CUDA-aware MPI is disabled).
3. **Partition divisibility & I/O:** `DomainPartition3D` requires even divisibility along each partitioned axis (`Nx % Px == 0`, etc.), and VTK output writes parallel `.pvtr` collection files plus per-rank `.vtr` pieces; throttle snapshot cadence on high-rank runs to avoid filesystem bottlenecks.
4. **Faraday subcycling ratio (`n_sub`) & implicit Hall–Faraday (`field_solver = :implicit_midpoint`):** In low-$\beta$, strongly magnetized regions ($\omega_{\text{whistler}} \gg \omega_{ci}$), explicit SSP-RK3 `n_sub` grows as $B / (n \Delta x^2)$. Pass `field_solver = :implicit_midpoint` (matrix-free Newton–Krylov implicit midpoint via `Krylov.gmres`, supported on both host and device arrays) to step stiff Hall–Faraday–GLM fields stably at $n_{\text{sub}} = 1$ without quadratic $\Delta x^2$ subcycling explosion.

---

## 9. Backend Support Summary

| Backend | Status | Notes |
| :--- | :--- | :--- |
| CPU (`KernelAbstractions.CPU`) | **Fully supported and tested** | Default backend; host `Array`s run native CPU kernels (`Polyester.@batch`, `FastBroadcast.@..`, `@_fma`) with `0 B` steady-state allocations. Full test suite runs in CI |
| CUDA (`CUDA.jl`) | **Full device execution (`local-only`)** | Full 1D/2D/3D hybrid `step!` (boundaries, reflecting obstacles, fused Faraday subcycle, `:implicit_midpoint`, `:isothermal`/`:adiabatic`/`:pe`/`:cgl`/`:inertial`), 1D/2D/3D Poisson & `:quasineutral`, `NeutralBGK` (relaxation + ETD2RK), `IonNeutralSource`, `Dougherty` (`conservative = true/false`), `Diagnostics`, and GPU-packed MPI halos verified locally on RTX 5070 (CUDA.jl 6.4.2, KA 0.9.48; kernels work on KA 0.9 and 0.10). No GPU runner in CI; `CoulombCollisionOperator` stages via persistent workspace buffers |
| AMDGPU / Metal / oneAPI | **KernelAbstractions-generic only** | No vendor-specific extension is shipped and no CI coverage exists; pass the vendor backend directly |

This table summarizes [Support Matrix](support_matrix.md) §2, which is the single source of truth. `test/test_gpu_backend.jl` and the `["device"]` benchmark group skip automatically when `CUDA.functional()` is false; no device measurement on this page is a CI pass/fail condition.
