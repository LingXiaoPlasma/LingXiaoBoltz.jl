# Computational Performance & Benchmarking

`LingXiaoDG.jl` is engineered from the ground up for high-performance kinetic plasma physics, focusing on maximum arithmetic throughput, minimal DRAM memory bandwidth, and kernel execution whose host-side allocation is independent of the problem size (see [§5](#5-allocation-free-hot-path) for the precise claim).

---

## 1. Throughput & Scaling Metrics

In high-order Discontinuous Galerkin discretizations on phase-space tensor-product meshes, computational performance is quantified by **Degrees of Freedom per second (MDOF/s)**:

$$\text{Throughput} = \frac{N_{\text{elements}} \times (p+1)^{D_{\text{phase}}}}{\Delta t_{\text{wallclock}}}$$

where:
- $P$ is the number of GLL nodes per dimension, $p = P - 1$ the degree. The default is $P = 4$ ($p = 3$);
  the supported range is $P \in \{2,3,4,5\}$ — see [Support Matrix](support_matrix.md) §1.
- $D_{\text{phase}}$ is the phase-space dimensionality (e.g. 4 for 1D3V, 5 for 2D3V, 6 for 3D3V).
- At the default $P = 4$: a 1D3V element holds $4^4 = 256$ DOFs, a 2D3V element $4^5 = 1{,}024$,
  a 3D3V element $4^6 = 4{,}096$. At $P = 5$ these become $5^4$, $5^5$ and $5^6$, i.e. the velocity
  work per element grows as $P^3$ in the velocity block.

---

## 2. Memory Optimization: 2-Register Low-Storage Integrator

For high-dimensional kinetic simulations, device global memory (DRAM / HBM) capacity is often the primary operational bottleneck.

`LingXiaoDG.jl` implements a fused 2-register Low-Storage SSP-RK2 integrator (`:lowstorage_rk2`):

```text
SSP-RK3:
  Memory: f (state) + f0 (stage base) + rhs (stage register) = 3 registers
  Stages 2 and 3 write the fused update into rhs and copy back, because the
  update reads neighbour nodes of its source and cannot run in place (M64).

Low-storage SSP-RK2:
  Memory: f (state) + f0 (stage base) = 2 registers (rhs = 0 bytes)
  Stage 1 writes f from f0, stage 2 writes f0 from f, then f0 is copied to f.
```

Both use the same fused stage-update kernel
`dest = c_base·f_base + c_src·f_src + c_dt·L(f_src)`, so neither writes a separate RHS array.

### Memory, cost per step, and time to solution

Low-storage RK2 removes one phase-space register: `pool.rhs` is allocated as an empty array, so
the stepper holds two copies of `f` instead of three, **33 % less distribution-function memory**.
That is the reliable benefit of `:lowstorage_rk2`.

Whether it is also *faster* depends on how `dt` is chosen. `benchmark/stepper_cost.jl` measures
both effects:

| Quantity (P = 4 unless noted) | SSP-RK3 | LS SSP-RK2 | RK2 / RK3 |
| :--- | ---: | ---: | ---: |
| Vlasov stages per step | 3 | 2 | 0.67 |
| Largest stable `c_cfl` (`compute_vlasov_dt`), P = 3 / 4 / 5 | 2.51 / 1.93 / 1.59 | 2.00 / 1.54 / 1.26 | 0.80 |
| Coupled 1D3V hybrid step, ms/step | 10.34 | 7.39 | 0.72 |
| Coupled 2D3V hybrid step, ms/step | 110.7 | 78.8 | 0.71 |
| Time to solution, **both at their own stability limit** | | | **0.89–0.90** |
| Time to solution, **same `dt`** (e.g. the default `cfl = 0.4`) | | | **0.71–0.72** |

So:

- at the default `cfl = 0.4`, far below both limits, the two steppers take the same `dt` and RK2
  is about **28 % cheaper** per unit simulated time;
- run each stepper at its own stability limit and RK3's 25 % larger stable step recovers most of
  that gap: RK2 is then only about **10 % cheaper**;
- both steppers are **second order** in time when coupled to the fields (the Strang coupling,
  [Numerical Verification](numerical_verification.md) §9), so RK3's extra stage buys stability,
  not accuracy.

Measurement: Linux (WSL2), Julia 1.13.1, 1 thread, KernelAbstractions CPU backend, `Float64`.
The stability limit is a bisection on `c_cfl`: stable means `sum(f²)` grows by less than 1 % over
1000 steps of a pure-Vlasov 1D3V problem, periodic in `x` and `v`. The per-step times are medians of
20 coupled hybrid steps on 8×(4,4,4) (1D) and 4×4×(4,4,4) (2D) grids.

An earlier version of this page reported a "1.27× throughput speedup" for RK2. That compared MDOF/s
per *step* against a 3-register RK3 baseline. It counted RK2's smaller number of stages as a speedup
and ignored the step-size difference.

---

## 3. Dynamic Block-Sparse Phase-Space Compression & Decoupled `(Px, Pv)` Velocity Basis

For sparse kinetic distributions (such as solar wind foreshocks, electron beams, lunar wakes, and magnetic reconnection exhausts), dense velocity grids waste $>90\%$ of memory on near-zero tail regions ($f < 10^{-7}$), and uniform $P^6$ 3D3V blocks require $4{,}096$ DOFs per block at $P = 4$.

`LingXiaoDG.jl` combines four orthogonal memory-reduction layers (`test/test_3d3v_memory_phase17.jl`):

1. **Boundary-Only Ghost Buffers & Signed Neighbor Table (`M88`):**
   - `f_bc_{x,y,z}_{left,right}` is allocated only for boundary blocks (`0` length on periodic axes without MPI exchange; `Ny * Nz * nvx * nvy * nvz` on non-periodic `x` faces, a $32\times$ reduction at $N = 32$).
   - `pool.neighbors` uses a signed convention: `nb > 0` for active interior block `nb`, `nb == 0` for an inactive/vacuum neighbor (`zero(FT)`), and `nb < 0` for boundary/MPI ghost slot `k = -nb`.
2. **Mixed-Precision Phase Space (`FT = Float32, FTF = Float64`):**
   - Stores distribution registers (`pool.f`, `pool.f0`, `pool.f_bc_*`) in `Float32` while keeping electromagnetic fields (`Bx, By, Bz, Ex, Ey, Ez, psi`) and moment reductions (`n, ux, uy, uz`) in `Float64`.
3. **1D3V / 2D3V / 3D3V Block-Sparse Velocity Grids (`sparse = true`, `M89`):**
   - Supported via `create_sparse_grid_1d3v`, `create_sparse_grid_2d3v`, `create_sparse_grid_3d3v`, or `Simulation(...; sparse = true)` (static seeded active-block layout on `step!`).
   - Experimental (`exp`) standalone helpers in `LingXiaoDG.BlockSparse` (not called automatically by `step!`):
     - `LingXiaoDG.BlockSparse.activate_halo_blocks!`: spawns adjacent blocks across both velocity faces (`±vx, ±vy, ±vz`) and spatial faces (`±x, ±y, ±z`, 10 faces in 2D3V and 12 faces in 3D3V) when face traces exceed $f_{\text{spawn}}$.
     - `LingXiaoDG.BlockSparse.prune_empty_blocks!`: reclaims blocks whose peak falls below $f_{\text{prune}}$ and compacts active blocks in lexicographic `(ix, iy, iz, ivx, ivy, ivz)` order.
4. **Decoupled 3D3V Nodal GLL Velocity Degree (`Pv`, `M93`):**
   - In 3D3V, `Simulation(...; P = 4, Pv = 3, sparse = true)` decouples the velocity GLL node count $P_v \in \{2, 3, 4\}$ from the spatial GLL node count $P_x = P$, storing `pool.f` with shape `(Pv, Pv, Pv, Px, Px, Px, max_blocks)`.
   - Reduces per-block storage by $(4/3)^3 \approx 2.37\times$ at $P_v = 3$ ($1{,}728$ DOFs/block) and $(4/2)^3 = 8.0\times$ at $P_v = 2$ ($512$ DOFs/block, matching Gkeyll's $p_v = 1$ velocity order).

### 3.1 $32^3 \times 8^3$ 3D3V Memory Scaling

For a $32^3$ spatial $\times$ $8^3$ velocity block grid ($16{,}777{,}216$ total blocks):

| Configuration | Precision & Stepper | Active Ratio | Total Memory (GiB) | Compression vs Baseline | Fits in 32 GB RAM / 12 GB GPU? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **0. Pre-Phase-17 Baseline (`f, f0, rhs` + 6D `f_bc_*`)** | `Float64`, `:ssprk3` | $100\%$ | **$2{,}305.12\text{ GiB}$** | $1.0\times$ | No / No |
| **1. M88 Structural Fix Only (compact face `f_bc_*`)** | `Float32`, `:lowstorage_rk2` | $100\%$ | **$525.12\text{ GiB}$** | $4.4\times$ | No / No |
| **2. M88 + M89 Block-Sparse `(Px=4, Pv=4)`** | `Float32`, `:lowstorage_rk2` | $8\%$ / $4\%$ | **$44.14\text{ GiB}$ / $22.07\text{ GiB}$** | $52.2\times$ / $104.4\times$ | At $4\%$ / No |
| **3. M88 + M89 + Decoupled `(Px=4, Pv=3)`** | `Float32`, `:lowstorage_rk2` | $8\%$ / $4\%$ | **$18.67\text{ GiB}$ / $9.34\text{ GiB}$** | **$123.5\times$ / $246.9\times$** | **Yes / Yes (at $4\%$)** |
| **4. M88 + M89 + Decoupled `(Px=4, Pv=2)`** | `Float32`, `:lowstorage_rk2` | $8\%$ / $4\%$ | **$5.59\text{ GiB}$ / $2.80\text{ GiB}$** | **$412.2\times$ / $824.4\times$** | **Yes / Yes** |

### 3.2 Measured 3D3V Accuracy & Throughput (`M92` Benchmark Suite)

Measured on a coupled 3D3V Circularly Polarized Alfvén Wave ($N_x=4, N_y=2, N_z=2, N_v=8^3$, 15 steps, $15.6\%$ active blocks [$1{,}280 / 8{,}192$ blocks], `:lowstorage_rk2`, `Float32` phase space / `Float64` fields) and a 3D3V Lunar Wake obstacle flow ($N_x=N_y=N_z=4, N_v=8^3$, 10 steps, $18.8\%$ active blocks [$6{,}144 / 32{,}768$ blocks]):

| Configuration | DOFs / Block | Alfvén Wall Time (`ms/step`) | Speedup vs Dense | Mass Drift $|\Delta M|/M_0$ | Alfvén $\text{rel\_err}(B_y)$ | Lunar Wake $\text{rel\_err}(B_z)$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dense `(Px=4, Pv=4)` Reference** | $4{,}096$ | $257.66\text{ ms}$ | $1.00\times$ | $1.29 \times 10^{-8}$ | $0.0$ | $0.0$ |
| **Block-Sparse `(Px=4, Pv=4)`** | $4{,}096$ | **$33.41\text{ ms}$** | **$7.71\times$** | $2.75 \times 10^{-5}$ | $2.22 \times 10^{-5}$ | $1.53 \times 10^{-7}$ |
| **Decoupled `(Px=4, Pv=3)` + Sparse** | $1{,}728$ | **$21.88\text{ ms}$** | **$11.78\times$** | $4.08 \times 10^{-5}$ | $1.26 \times 10^{-2}$ | $6.85 \times 10^{-4}$ |
| **Decoupled `(Px=4, Pv=2)` + Sparse** | $512$ | **$7.95\text{ ms}$** | **$32.41\times$** | $1.23 \times 10^{-4}$ | $2.98 \times 10^{-2}$ | $3.92 \times 10^{-3}$ |

### 3.3 Numerical & Physical Trade-Offs and Configuration Guidelines

While **compact boundary buffers (`M88`)** have **zero numerical or physical cost** (bitwise identical to full-volume buffers), the other three levers introduce specific, tunable trade-offs:

1. **Mixed Precision (`FT = Float32, FTF = Float64`):**
   - **Trade-off:** Single-precision distribution storage sets a machine-epsilon floor of $\epsilon_{\text{f32}} \approx 1.19 \times 10^{-7}$, raising long-time periodic mass drift from $\sim 10^{-14}$ to $\sim 10^{-6}\text{--}10^{-5}$.
   - **Physical impact:** Negligible for nonlinear space-plasma problems (shocks, wakes, magnetospheres, reconnection) where $\delta f / f_0 \sim 10^{-2}\text{--}1$, but unsuitable for tiny-amplitude linear wave/echo studies with $\delta f / f_0 \lesssim 10^{-6}$.
2. **Dynamic Block Sparsity (`sparse = true`):**
   - **Trade-off:** Blocks with $\max |f| < f_{\text{prune}}$ are dropped, truncating the extreme Maxwellian wings ($v \gtrsim 3.5\,v_{\text{th}}$) at the threshold level ($\sim 10^{-5}$ in mass and fourth-order moments). Specular conducting walls and Boris rotation use an $O(\log N_{\text{active}})$ binary search fallback (`_lookup_block_3d`) when `n_active < total_dense_blocks`.
   - **Physical impact:** Tenuous suprathermal populations (such as diffuse foreshock beams with $n_{\text{beam}}/n_0 < f_{\text{spawn}}$) will be clipped unless $f_{\text{spawn}}$ and $f_{\text{prune}}$ are set below the beam density (e.g., $10^{-8}\text{--}10^{-7}$).
3. **Decoupled Velocity Degree (`Pv < Px`):**
   - **Trade-off (GLL Quadrature Exactness):** $P_v$-node Gauss–Lobatto–Legendre quadrature integrates polynomials exactly up to degree $2 P_v - 3$ (degree **5** for $P_v = 4$, degree **3** for $P_v = 3$, and degree **1** for $P_v = 2$). While discrete density $n = \int f\,d^3v$ is normalized to machine precision by `seed_maxwellian_blocks_3d!` and `InflowBoundary`, higher moments ($\mathbf{u}, \mathsf{P}$) incur quadrature errors when the thermal speed is narrower than a velocity block ($v_{\text{th}} \lesssim \Delta v$).
   - **Trade-off (Velocity-Space Dissipation):** Lower velocity degree $p_v = P_v - 1$ increases upwind numerical dissipation across velocity-block faces, smoothing fine velocity-space filamentation (Landau phase mixing, sharp loss-cone boundaries, high cyclotron harmonics) unless $N_v$ is increased.

| Physics Regime / Goal | Recommended Configuration | Memory at $32^3 \times 8^3$ | Rationale |
| :--- | :--- | :--- | :--- |
| **Linear dispersion, Landau damping, cyclotron resonances, fine velocity filamentation** | `P = 4, Pv = 4, sparse = true` (`Float64` or `Float32`) | $22\text{--}44\text{ GiB}$ (`Float32`) | Preserves full 4th-order ($p_v = 3$) velocity accuracy and degree-5 GLL quadrature while still achieving $50\times\text{--}100\times$ compression from `M88` + 3D3V block sparsity. |
| **3D global magnetosphere, lunar wake, or bow shock on a workstation (balanced fidelity)** | `P = 4, Pv = 3, sparse = true, FT = Float32` | **$9.3\text{--}18.7\text{ GiB}$** | Retains quadratic ($p_v = 2$, Simpson-rule exactness) velocity profiles per block; captures magnetic field and wake profiles to $< 0.1\%\text{--}3\%$ at $12\times$ faster stepping. |
| **Fast 3D exploratory runs or single 12 GB GPU memory budget** | `P = 4, Pv = 2, sparse = true, FT = Float32` (with $v_{\text{th}} \ge \Delta v$) | **$2.8\text{--}5.6\text{ GiB}$** | $412\times\text{--}824\times$ memory reduction and $32\times$ speedup; best when the thermal core spans $\ge 2$ velocity blocks per axis so linear ($p_v = 1$) elements resolve the core. |

---

## 4. Continuous Benchmarking with `AirspeedVelocity.jl`

All performance benchmarks are organized in the `benchmark/` folder and automated using [`BenchmarkTools.jl`](https://github.com/JuliaCI/BenchmarkTools.jl) and [`AirspeedVelocity.jl`](https://github.com/MilesCranmer/AirspeedVelocity.jl).

### Running Microbenchmarks Locally

```bash
julia --project=benchmark benchmark/benchmarks.jl
```

The benchmark suite (`SUITE`) measures:
1. **Kinetic DG RHS:** 1D3V and 2D3V stage updates for both SSP-RK3 and Low-Storage RK2.
2. **Moments:** Multi-threaded atomic parallel reductions over phase space.
3. **Electrodynamics:** Hyperbolic GLM Faraday field solver and subcycled whistler propagation.
4. **Block-Sparse Lifecycle:** Dynamic block halo activation and memory compaction throughput.
5. **3D3V Core (`["3d3v"]`):** full 6D `step!` at $P=4$, reported in ms/step and MDOF/s.
6. **Allocation Gate (`["allocations"]`):** asserts that one `step!` allocates nothing that scales with the grid.
7. **Device (`["device"]`):** 2D3V `step!` on the CUDA backend; skipped when `CUDA.functional()` is false.

---

## 5. Allocation-Free Hot Path

Before M43, every stage of every stepper created fresh field-sized temporaries with
`copy`/`similar` (`Bx0`, `By0`, `Bz0`, `psi0`, the Faraday/GLM derivative scratch, the Ohm
gradients and the `B_tot` arrays). On a $4\times4\times(4,4,4)$ 2D3V grid that cost
**~820 KiB per `step!`** and became the dominant per-step memory traffic once the kernels
themselves were allocation-free.

`Simulation` now owns a `StepWorkspace` (`src/core/Workspace.jl`):

```julia
mutable struct StepWorkspace{FT, A, F}
    B_tot::NTuple{3, A}     # total field for Ohm's law (split background field)
    B_old::NTuple{4, A}     # (Bx, By, Bz, psi) snapshots owned by the time steppers
    B_sub::NTuple{4, A}     # the same, owned by the Faraday subcyclers (must not alias B_old)
    dRHS::NTuple{4, A}      # Faraday/GLM right-hand sides
    d_dx::A; d_dy::A; d_dz::A; d_extra::NTuple{12, A}  # 12 shared SBP derivative slots
    R_raw; coll_bufs; A_solve; J_prev; cgl_pdiv        # lazy collision, inertia and CGL buffers
    coll_offsets; coll_blocks; poisson_solver          # cached CSR cell map and Poisson solver
end
```

Every field solver takes an optional `work` keyword; `work === nothing` keeps the old
allocating path for callers that build their own arrays. The workspace is created in the
`Simulation` constructor on the simulation backend (device arrays for CUDA).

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

Measurement: Windows 11, Julia 1.13.3 (`arrowlake-s`), `Float64`, native CPU kernels with
`Polyester.@batch` multi-threading, `FastBroadcast.@..` updates, and symmetric `MuladdMacro.@muladd`
FMA fusion (`1T` and `4T`), after two warm-up calls. Because the native CPU path bypasses
KernelAbstractions/PoCL dispatch in steady state, single-step host heap allocations are **0 bytes**
across 1D, 2D, and 3D (single-threaded and multi-threaded).

---

### 5.1 Grid- and degree-independence (strict `0` B gate)

Since Phase 20 eliminated KernelAbstractions host launch overhead, dynamic runtime `Val(...)`
dispatch, and `Threads.@threads` closure allocations on the CPU hot path (using `Polyester.@batch`,
`FastBroadcast.@..`, static `P` / closure branch trees, and pre-allocated workspaces across steppers,
Poisson solvers, multi-species, diagnostics, collisions, CFL alleviation, IMEX, and curvilinear metrics),
every configuration in `test/test_alloc_scaling.jl` and `test/test_allocations.jl` measures **0 bytes**
per steady-state call regardless of grid refinement or polynomial degree ($P \in \{2, 3, 4, 5\}$):

| Configuration | coarse grid | grid refined 2× | $P \in \{2,3,4,5\}$ |
| :--- | ---: | ---: | ---: |
| 1D3V (`:ssprk3`, `:lowstorage_rk2`, `:poisson_rk2`) | 0 B | 0 B | 0 B |
| 2D3V (`:ssprk3`, `:lowstorage_rk2`, `:poisson_rk2`) | 0 B | 0 B | 0 B |
| 3D3V (`:ssprk3`, `:lowstorage_rk2`, `:poisson_rk2`) | 0 B | 0 B | 0 B |

**Policy.** Steady-state stepping on CPU enforces strict **0-byte** host heap allocation across
`test/test_allocations.jl` (`45` kernel/stepper checks), `test/test_alloc_scaling.jl` (`19` grid-
and degree-scaling checks), and `benchmark/benchmarks.jl`:

1. every coupled `step!` across 1D/2D/3D and `:ssprk3` / `:lowstorage_rk2` / `:poisson_rk2` allocates `0 B`;
2. refining every spatial direction 2× keeps allocations at `0 B`;
3. varying polynomial order $P \in \{2, 3, 4, 5\}$ keeps allocations at `0 B` and maintains `JET.@test_opt`
   inference cleanliness (`test/jet_check.jl`).

### 5.2 Distributed step timing (2 and 4 ranks)

Measured with Microsoft MPI 10.1 on one workstation (Julia 1.13, Windows, CPU backend),
`Nv = (2,2,2)`, `P = 4`, ghost exchange through the token API
(`benchmark/mpi_scaling.jl`). Each rank owns `NX × 4 × 4` elements of a 1D decomposition;
`T_serial` is the same total element count run in one process without exchange.

**2 ranks**

| NX | T_serial (ms) | T_step (ms) | T_nowait (ms) | T_local (ms) | speedup | halo share | overlap gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 437.7 | 279.2 | 276.6 | 222.5 | 1.57× | 20.3 % | −0.9 % |
| 8 | 1231.5 | 553.0 | 555.0 | 447.3 | 2.23× | 19.1 % | +0.4 % |
| 12 | 1929.0 | 1242.9 | 1204.1 | 904.8 | 1.55× | 27.2 % | −3.2 % |

**4 ranks**

| NX | T_serial (ms) | T_step (ms) | T_nowait (ms) | T_local (ms) | speedup | halo share | overlap gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1265.5 | 409.0 | 384.2 | 299.1 | 3.09× | 26.9 % | −6.5 % |
| 8 | 1985.1 | 791.6 | 767.5 | 521.0 | 2.51× | 34.2 % | −3.1 % |
| 12 | 3126.9 | 1057.2 | 1033.5 | 880.6 | 2.96× | 16.7 % | −2.3 % |

Definitions: `T_step` issues the exchange at the start of the stage and waits after Ohm's law
(deferred wait); `T_nowait` waits immediately after the send (no overlap); `T_local` disables
the exchange entirely and is a lower bound; `halo share = (T_step − T_local)/T_step`;
`overlap gain = (T_nowait − T_step)/T_nowait` — **positive means the deferred wait pays off**.

**Result: the deferred wait does not pay off.** The gain is −6.5 % … +0.4 %, i.e. inside
measurement noise and on the negative side in five of six configurations. The overlap window
(moment reduction + Ohm's law) is therefore much smaller than the exchange latency, and moving
the wait later cannot hide it. The explicit `halo_begin`/`halo_wait` token design is still the
right *correctness* structure — a skipped wait no longer compiles — but it should not be
presented as a performance feature.

Two consequences:

1. **Halo share of 17–34 % caps the speedup** at 1.6–3.1× on this hardware; the best measured
   values are 2.23× (2 ranks, NX = 8) and 3.09× (4 ranks, NX = 4).
2. **Non-monotonic behaviour** (2 ranks: NX = 12 slower than NX = 8; 4 ranks: NX = 8 slower
   than NX = 4) points at cache/GC effects rather than communication, and must be separated
   before any further tuning claim.

Next diagnostic, in this order: time `mpi_ghost_exchange!` on its own (outside `step!`) to get
the exchange latency; compare it with the moments+Ohm window. If latency ≫ window, the only
remaining levers are *less* communication (lower-order face values, fewer exchanges per step)
or lower latency (pinned/device-staged buffers), not better scheduling.

#### Measured exchange latency vs the overlap window

`benchmark/mpi_halo_latency.jl`, 2 ranks, 20 repetitions:

| NX | T_exchange (ms) | T_window (ms) | ratio |
| ---: | ---: | ---: | ---: |
| 4 | 12.96 | 5.51 | 2.35 |
| 8 | 26.43 | 11.01 | 2.40 |

`T_window` is `compute_moments_3d!` + `compute_ohm_electric_field_3d!` on the same subdomain —
the only work that can legitimately sit between `halo_begin` and `halo_wait`. The exchange costs
**2.4×** the window, and a step performs four exchanges (one per RK stage), so per step the
exchange is ≈52 ms against a window of ≈22 ms at NX = 4. Perfect overlap could therefore save at
most ~22 ms of a 279 ms step (8 %), which is consistent with the measured ≈0 % gain.

The ratio being *stable* at 2.4 while the problem doubles is the interesting part: it means the
exchange cost scales with the packed volume, not with latency. Combined with the fact that the
wait is already hidden by the window, the dominant term is most likely the **host-staged
pack/unpack** (local `memcpy` of the face planes), which cannot overlap with anything. That
redirects the work from scheduling to data movement:

1. pack/unpack on the device (CUDA-aware) instead of staging through `Array`;
2. exchange fewer values per face (lower-order moments instead of `P³ × P²` nodal planes);
3. exchange once per step and reconstruct rather than once per stage — needs a measured
   accuracy check before it can be proposed.

#### Where the exchange time actually goes

`benchmark/mpi_pack_split.jl`, 2 ranks, 20 repetitions:

| NX | T_full (ms) | T_pack (ms) | T_unpack (ms) | T_mpi (ms) | MPI share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12.77 | 7.28 | 1.51 | 3.98 | 31 % |
| 8 | 26.75 | 15.58 | 3.82 | 7.35 | 27 % |

**70 % of the exchange is host-side data movement**, and it is the *pack* that dominates
(57–58 %) — twice the unpack cost. The reason is the access pattern: packing gathers six
strided face planes out of the 7-D `f` array, while unpacking writes into contiguous ghost
buffers. MPI itself is only 27–31 %.

This settles the M52c direction: the lever is the gather, not the schedule. In order of expected
value: store (or maintain) the face values contiguously so pack becomes a `copyto!`; drop host
staging on device runs; and only then consider exchanging fewer values. At NX = 4 the pack alone
costs 4 × 7.3 ms ≈ 29 ms per step, i.e. ~10 % of a 279 ms step.

## 6. Native CPU kernels

The KernelAbstractions kernels are written for GPUs: one work-item per node, a `@localmem` tile and
`@synchronize` barriers. On the KernelAbstractions CPU backend that costs about 25 ns per degree of
freedom per fused stage. For host `Array`s, the fused stage updates and moment reductions (1D3V,
2D3V, 3D3V) and the 1D3V and 3D3V positivity limiters instead run as element loops
(`src/kernels/KernelsVlasovCPU.jl`):
- threads over blocks;
- each row of the contiguous velocity index processed as a `StaticArrays` vector;
- the moments formed per block in parallel, then accumulated in block order.

Device arrays keep the KernelAbstractions kernels.

The stage updates and the limiters reproduce the KernelAbstractions arithmetic term for term,
so they are **bitwise identical** at `P = 2…5`, with periodic and with physical ghost planes
(`test/test_cpu_kernels.jl`). The moment reduction is deterministic and
independent of the thread count. The KernelAbstractions version accumulates with atomics, whose
order depends on the backend, so the two agree to $10^{-13}$, not bitwise.

`benchmark/cpu_kernels.jl`, 4×4×(4,4,4) 2D3V blocks, random data:

| | 1 thread: KA | native | speedup | 8 threads: KA | native | speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fused stage, `P = 3` | 4.39 ms | 1.92 ms | 2.3× | 0.94 ms | 0.62 ms | 1.5× |
| fused stage, `P = 4` | 25.7 ms | 5.27 ms | 4.9× | 3.69 ms | 1.17 ms | 3.2× |
| fused stage, `P = 5` | 81.1 ms | 18.8 ms | 4.3× | 11.6 ms | 3.16 ms | 3.7× |
| moments, `P = 4` | 4.02 ms | 0.71 ms | 5.7× | 0.65 ms | 0.16 ms | 4.0× |
| coupled `step!`, `:ssprk3`, `P = 4` | 108.2 ms | 29.4 ms | 3.7× | 18.2 ms | 7.2 ms | 2.5× |
| coupled `step!`, `:lowstorage_rk2`, `P = 4` | 75.8 ms | 19.9 ms | 3.8× | 12.8 ms | 5.1 ms | 2.5× |

At `P = 4` the native stage update runs at 5.0 ns/DOF on one thread (1.1 ns/DOF on eight).

3D3V, 3³×(3,3,3) blocks, random data:

| | 1 thread: KA | native | speedup | 8 threads: KA | native | speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fused stage, `P = 3` | 12.2 ms | 5.7 ms | 2.1× | 1.9 ms | 1.2 ms | 1.6× |
| fused stage, `P = 4` | 81.8 ms | 20.7 ms | 3.9× | 11.1 ms | 3.0 ms | 3.8× |
| fused stage, `P = 5` | 333 ms | 94.0 ms | 3.5× | 44.1 ms | 15.5 ms | 2.8× |
| moments, `P = 4` | 7.2 ms | 2.9 ms | 2.5× | 1.4 ms | 0.8 ms | 1.8× |
| coupled `step!`, `:ssprk3`, `P = 4` | 328 ms | 87.7 ms | 3.7× | 52.8 ms | 24.0 ms | 2.2× |
| coupled `step!`, `:lowstorage_rk2`, `P = 4` | 217 ms | 60.9 ms | 3.6× | 37.0 ms | 18.3 ms | 2.0× |

1D3V, 32×(4,4,4) blocks, random data:

| | 1 thread: KA | native | speedup | 8 threads: KA | native | speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fused stage, `P = 3` | 2.32 ms | 0.84 ms | 2.8× | 0.43 ms | 0.50 ms | 0.9× |
| fused stage, `P = 4` | 5.56 ms | 1.93 ms | 2.9× | 0.98 ms | 0.50 ms | 2.0× |
| fused stage, `P = 5` | 19.6 ms | 5.90 ms | 3.3× | 2.75 ms | 1.13 ms | 2.4× |
| coupled `step!`, `:ssprk3`, `P = 4` | 39.8 ms | 11.5 ms | 3.5× | 7.7 ms | 4.8 ms | 1.6× |
| coupled `step!`, `:lowstorage_rk2`, `P = 4` | 27.8 ms | 8.1 ms | 3.5× | 4.7 ms | 2.2 ms | 2.1× |

1D3V grids are small: at `P = 3` on 8 threads the native stage update is slightly *slower* than the
KernelAbstractions one, because spawning tasks costs as much as the work. Running small loops on
one thread instead was tried and measured worse overall at 8 threads, so it was not kept.

In the native 3D3V `step!` on one thread, the stage update is 62 % of the time, the moments 17 %
and the limiter 7 %. The field solver, Ohm's law and boundary handling together are under 5 %.

Linux (WSL2), Julia 1.13.1, `Float64`, medians after 3 warm-up calls (15 calls for 2D, 5–7 for 3D).

Scope: the 2D3V limiter, the field solvers and the boundary/ghost kernels still use the
KernelAbstractions CPU backend. In 3D3V they are a small share of the step; in 2D3V, on one
thread, they are most of what remains after the stage update.
To force the KernelAbstractions kernels on the host, e.g. to compare, set `LINGXIAODG_KA_CPU=1`
before loading the package, or `LingXiaoDG.KernelsVlasovCPU._FORCE_KA_CPU[] = true` at run time.

The throughput tables in §5 were measured with the KernelAbstractions kernels and predate this change.

---

## 7. CUDA device kernels (local-only)

KernelAbstractions 0.9, which CUDA.jl 6 requires, only lets a work-item keep a plain variable across
`@synchronize` on GPU backends; on its CPU backend such variables are undefined after the barrier.
The kernels now re-derive every per-work-item value inside each barrier-separated region, and use
`@index(Group, Linear)` for the block index. They load and run on both KA 0.9 and 0.10, and the CPU
results are unchanged (the bitwise native-vs-KA tests and the fingerprints pass on 0.10). The 2D3V
moment kernel's workgroup was `(P, P, P, P²)`, i.e. 3125 work-items at `P = 5`, above CUDA's limit
of 1024. It is now `(P, P, P, P)` with a loop over `y`, like the 3D kernel.

`benchmark/gpu_kernels.jl`, RTX 5070, CUDA.jl 6.4.2, KA 0.9.45, `Float64`:

| | native CPU (1 thread) | RTX 5070 | speedup |
| :--- | ---: | ---: | ---: |
| 2D3V fused stage, 4096 blocks, `P = 4` (4.2 M DOF) | 20.5 ms | 1.70 ms | 12× |
| 3D3V fused stage, 1728 blocks, `P = 4` (7.1 M DOF) | 45.4 ms | 2.91 ms | 16× |

Device and CPU agree for the stage update, moments and limiter in 1D/2D/3D at `P = 3,4,5`; the worst
relative error is 1.6e-14.

### 7.1 Coupled `step!` on the device (M72)

A full hybrid `step!` now runs on `CuArray`s, with scalar indexing disallowed:
- the SBP-SAT derivatives and the generalized Ohm's law (isothermal and `:pe` closures) have
  device kernels in `src/fields/FieldKernels.jl`, written with the host loops' expressions in the same
  order. On the KA CPU backend they match the host loops **bitwise** (`test/test_cpu_kernels.jl`);
- the device moment reduction is now barrier-free: one work-item per spatial node and block sums
  its `P³` velocity nodes. The old kernel let one work-item in `P³` do that sum while the rest
  idled, which was 60 % of the GPU step; the new one is 15× faster.

After 3–5 coupled steps, device and CPU agree to ≤ 3e-14 relative in `f`, `B`, `E` and `n`, in
1D/2D/3D, for both steppers, with `Te = 0` and `Te = 0.5`. `test_gpu_backend.jl` checks this
whenever a device is present.

`benchmark/gpu_kernels.jl`, coupled `step!`, `P = 4`, three runs:

| | native CPU (1 thread) | RTX 5070 | speedup |
| :--- | ---: | ---: | ---: |
| 2D3V `:ssprk3`, 4.2 M DOF | 123–128 ms | 15.8–19.2 ms | 7–8× |
| 2D3V `:lowstorage_rk2`, 4.2 M DOF | 84–87 ms | 12.0–17.2 ms | 5–7× |
| 3D3V `:ssprk3`, 7.1 M DOF | 225–235 ms | 21.8–28.0 ms | 8–11× |
| 3D3V `:lowstorage_rk2`, 7.1 M DOF | 155–158 ms | 15.7–20.2 ms | 8–10× |

The device times vary by about 30 % between runs; the card is shared with the WSL desktop.

### 7.2 Fused Faraday subcycle (M72b)

The table above was launch-bound: each SSP-RK3 Faraday stage issued separate derivative passes and
broadcasts, about 570 launches per 3D step. On the device, a stage is now three kernels
(`FieldKernels.subcycle_device!`):
1. Ohm's law with the B and n derivatives evaluated in-kernel;
2. the Faraday–GLM right-hand side;
3. the SSP-RK3 combination for all fields.

The right-hand side cannot fuse into the update, because it reads neighbouring nodes the update
overwrites. On the KA CPU backend a full subcycle reproduces the host subcycler bitwise.

| coupled `step!`, `P = 4`, RTX 5070 | before | fused | vs native CPU (1 thread) |
| :--- | ---: | ---: | ---: |
| launches per 3D3V step | 569 | 131 | |
| 2D3V `:ssprk3`, 4.2 M DOF | 15.8–19.2 ms | 11.5–12.1 ms | 11× |
| 3D3V `:ssprk3`, 7.1 M DOF | 21.8–28.0 ms | 15.9–17.4 ms | 14–15× |
| 3D3V `:lowstorage_rk2`, 7.1 M DOF | 15.7–20.2 ms | 10.7–11.0 ms | 15× |

### 7.3 Domain boundaries and obstacles on the device (M72c)

The 1D/2D/3D domain boundaries (inflow, outflow, conducting wall, and the 1D reflecting wall) and the
immersed obstacles (sphere, cylinder, ellipsoid; absorbing particles; conducting or dielectric
fields) have device kernels.
- **Isbits descriptors:** the boundary and obstacle specifications hold `Symbol`s, so they are
  reduced to isbits descriptors before launch.
- **Host scalars:** the global reductions (inflow normalisation, block counts) are computed on the
  host once per call.
- **Equivalence:** on the KA CPU backend every face type and obstacle shape reproduces the host
  loops bitwise. The one exception is the inflow ghost Maxwellian, whose `exp` comes from POCL's math
  library and differs by 1 ulp for some arguments; that check uses `rtol = 1e-14`.
- **On the RTX 5070:**
  - the lunar-wake setup (inflow/outflow box with a spherical Moon) agrees with the CPU after 5 steps
    to ≤ 2e-14;
  - `test_gpu_backend.jl` checks a 2D inflow/outflow box with a sphere, and a 3D box with
    inflow/outflow/wall faces and an ellipsoid;
  - the obstacle keywords of the hybrid and 3D multi-species steppers now accept any
    `AbstractObstacle`; they previously accepted only `SphericalObstacle`.

### 7.4 Remaining steppers and closures (M73)

| Path | Device status | Agreement with CPU (RTX 5070) |
| :--- | :--- | :--- |
| LTS hybrid (1D, 2D) | worked unchanged | ≤ 9e-16 after 3 steps |
| Boris–Strang (1D, 2D) | worked unchanged | ≤ 2e-15 |
| Dougherty collisions (1D, 2D, 3D) | worked unchanged | ≤ 6e-16 |
| `:cgl` closure (1D, 2D, 3D) | ported (`foreach_node!`) | ≤ 1.4e-14 incl. `Pe_par`, `Pe_perp` |
| `:inertial` closure (1D, 2D, 3D) | ported (`foreach_node!`) | ≤ 8.1e-14 |
| IMEX ARS(2,2,2) hybrid (1D, 2D) | ported, new implicit solver | ≤ 1.2e-14 at `dt = 1e-3` |

`FieldKernels.foreach_node!(f, A)` runs an unchanged point-wise loop body once per index, on the
device or as the original loop on the host. The closure and IMEX explicit loops use it.

**The IMEX implicit velocity stage** needs a different algorithm on the device. On the host each
spatial node's `P³ × P³` system is factorised with LAPACK, and the velocity blocks are coupled by
Gauss–Seidel sweeps. On the device, each (spatial node, block) work-item instead factorises its
system in private memory with unpivoted Gaussian elimination, and the block coupling is iterated
Jacobi-style.

Both paths now iterate until a sweep changes the solution by less than `sweep_tol = 1e-14` relative
to `max |f*|`, up to `n_sweeps = 30` (M74). Until M74 the host default was a fixed 3 Gauss–Seidel
sweeps, which was not converged at larger stage steps. Measured against a fully converged solve:

| stage step `c_dt` | host, old default (3 sweeps) | host, new default | device |
| :--- | ---: | ---: | ---: |
| 1e-3 | 2e-12 | 0 | 2e-15 |
| 2e-2 | 3e-6 | 2e-16 | 2e-15 |
| 1e-1 | 2e-4 | 5e-16 | 3e-15 |
| 3e-1 | 7e-3 | 3e-15 | — |

The new host default costs 1.0–1.8× the old one per implicit stage (the LU factorisations, which are
unchanged, dominate). Host and device now reach the same solution under default settings;
`test_gpu_backend.jl` checks a full IMEX step at `dt = 0.02`, where the old default differed by
2e-8. IMEX results at large stage steps change by the old default's iteration error. The
device solver holds the local system in a 64 × 64 private matrix, so it supports `P ≤ 4`; `P = 5`
raises an `ArgumentError` on device arrays.

While porting, a host bug turned up: the 2D implicit stage sized its LU cache for 16 spatial nodes
per block, which is correct only at `P = 4`. At `P = 5` a 2D IMEX step failed with a `BoundsError`.
It is now sized `P²`.

**Krylov solver for the host implicit stage (M75).** The M74 table stops at `c_dt = 0.3`, which
hides the problem. IMEX exists for large steps, `Ω Δt ≳ 10`, so the stage step is `c_dt · Ω ≈ 3`.
In that regime block Gauss–Seidel barely converges. Gyration couples the velocity blocks in closed
loops, and with a large stage almost all of a block's content passes on to the next block around
the loop, so each sweep removes only a small part of the error. Jacobi block-preconditioned
GMRES and BiCGStab did no better: their iteration counts also grow linearly with `c_dt`.

The host default is now GMRES from [Krylov.jl](https://github.com/JuliaSmoothOptimizers/Krylov.jl),
preconditioned by one block Gauss–Seidel sweep and solved one spatial node at a time. The nodes are
independent, so the Krylov vectors hold only one node's velocity space (`P³ × blocks`), and each
node takes only the iterations it needs. Measured on a 2D case with 3 × 2 elements, 4³ velocity
blocks, `P = 4`, against a fully converged reference:

| `c_dt` | Gauss–Seidel, 30 sweeps: error | time | GMRES (`krylov_rtol = 1e-14`): error | time |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 1e-15 | 0.69 s | 8e-15 | 0.44 s |
| 0.3 | 3e-15 | 0.91 s | 9e-14 | 0.68 s |
| 1 | 2e-7 | 1.22 s | 5e-14 | 0.97 s |
| 3 | 1e-3 | 1.12 s | 3e-14 | 1.67 s |
| 10 | 6e-2 | 1.22 s | 4e-14 | 2.56 s |

In 1D with 8³ velocity blocks, 30 Gauss–Seidel sweeps leave errors of 5e-4 at `c_dt = 1` and 2e-1
at `c_dt = 10`. At large `c_dt` the sweep-change test also stalls at a round-off floor near 1e-13,
so plain Gauss–Seidel cannot report convergence there. GMRES stops on its residual instead.
`solver = :gauss_seidel` keeps the old iteration. Both solvers now warn once per session when they
stop before reaching their tolerance; before M75, an unconverged stage returned silently.

A sparse direct LU of each node's velocity system (SuiteSparse) is exact in one solve at any
`c_dt`, but it does not scale: 27 ms per node at 4³ blocks, 0.73 s and 171 MB of fill at 8³, and
8.6 s and about 1 GB at 12³.

The device solver is unchanged (Jacobi block sweeps, `n_sweeps = 30`). It is accurate only for
`c_dt · Ω ≲ 0.3`, and now warns when it stops early.

**Coulomb collisions with device pools (M74).** The cross-species Coulomb operator is a host loop:
its conservative projection solves a 4 × 4 Gram system per spatial node and species set. With device
pools, the species distributions are copied once per evaluation into persistent host buffers in the
`CoulombWorkspace`, the operator runs on the host, and the result is copied back. Before M74 the
operator indexed the device arrays directly and failed. With device pools it agrees with the
host-array run to ≤ 2e-14 after three collision steps (`test_gpu_backend.jl`). It does not *run* on
the device; the transfer costs a host round trip of the distribution per evaluation. The
multi-species 1D/2D steps have not been tried on the device.

---

## 8. Backend Support Matrix

| Backend | Status | Notes |
| :--- | :--- | :--- |
| CPU (`KernelAbstractions.CPU`) | Fully supported and tested | All tests run here; PoCL backend of KernelAbstractions 0.10 |
| CUDA | **Partial — kernel execution on a device is blocked upstream** | `ext/LingXiaoDGCUDAExt.jl` provides device workspace allocation, pinned host staging, synchronous copies and device identification only. Full device runs are blocked because `CUDACore` requires `KernelAbstractions = "0.9.38"` while the kernels are written against the 0.10 macro semantics |
| AMDGPU / Metal / oneAPI | KernelAbstractions-generic, not tested in CI | No package-specific extension is shipped; the stubs and their weak dependencies were removed in M42 |

This table is a copy of [Support Matrix](support_matrix.md) §2, which is the source of truth.

`test/test_gpu_backend.jl` skips itself entirely when `CUDA.functional()` is false, and the
device benchmark group stays dormant in the same situation. No device number in these pages is a
CI pass/fail condition: no runner has a GPU, so device measurements are recorded as `local-only`.
