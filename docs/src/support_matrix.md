# Support Matrix

This page is the **single source of truth** for what `VlasovDG.jl` supports. Every other page quotes
it rather than restating it, and `docs/check_claims.jl` verifies three things on every build:

1. no forbidden phrasing appears anywhere under `docs/src/` (see §5);
2. the degree contract published here matches the node counts for which kernels actually exist;
3. every row below has a non-empty `Verified:` cell naming a CI job, a test file, or `local-only`.

If you are about to add a capability claim to any page, add the row here first.

<!-- DEGREE_CONTRACT: 2,3,4,5 -->

---

## 1. Polynomial degree

`P` is the number of GLL nodes per dimension; the polynomial degree is `p = P - 1`. The default is
`P = 4`. **The supported range is `P ∈ {2,3,4,5}`.** `P = 6` is not a goal and is not instantiated:
the extra compile time and register pressure buy nothing the current physics needs. Only
`P ∈ {3,4}` is precompiled; `P = 5` is instantiated on demand.

| Layer | `P=2` | `P=3` | `P=4` | `P=5` | `P=6` | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Basis construction `gll_basis(Val(P), FT)` | ✓ | ✓ | ✓ | ✓ | ✓ | `test/test_basis_degree.jl` |
| 1D3V / 2D3V / 3D3V Vlasov RHS and stage kernels | ✓ | ✓ | ✓ | ✓ | — | `test/test_degree_simulation.jl` |
| Moment kernels (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_degree_simulation.jl` |
| Zhang–Shu limiter (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_limiter.jl` |
| Subcell positivity limiter (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_phase18_trixi_sciml.jl` |
| Trixi `MortarL2` & `StructuredMesh` adapters | ✓ | ✓ | ✓ | ✓ | — | `test/test_phase18_trixi_sciml.jl` |
| Grids, pools, Ohm's law, Faraday–GLM, Poisson | ✓ | ✓ | ✓ | ✓ | — | `test/test_degree_simulation.jl`, `test/test_poisson_multidim.jl` |
| Boundary conditions (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_3d_boundaries.jl` |
| Immersed obstacles | ✓ | ✓ | ✓ | ✓ | — | `test/test_obstacles.jl` |
| Diagnostics, IO, VTK writers | ✓ | ✓ | ✓ | ✓ | — | `test/test_diagnostics.jl`, `test/test_io_simulation.jl` |
| Collisions (Dougherty + Coulomb) | ✓ | ✓ | ✓ | ✓ | — | `test/test_collisions.jl`, `test/test_coulomb_collisions.jl` |
| IMEX ARK steppers | — | ✓ | ✓ | ✓ | — | `test/test_imex_degree.jl` |
| CFL alleviation (LTS shells, Boris) | ✓ | ✓ | ✓ | ✓ | — | `test/test_cfl_degree.jl` |
| Curvilinear metrics and GCL invariants | — | ✓ | ✓ | ✓ | — | `test/test_curvilinear_degree.jl` |
| **Multi-species entry points** | — | — | ✓ | — | — | `test/test_multispecies_3d.jl` (`GLLBasis4`-typed) |
| Precompiled (no first-call latency) | — | ✓ | ✓ | — | — | `test/test_precompile.jl` |

**Caveat that matters in practice:** `compute_multispecies_moments_*!` and `step_multispecies_*!` are
still annotated `basis::GLLBasis4{FT}` (`src/MultiSpecies.jl`), so a multi-species run is `P = 4`
only. Everything else in the table is generic in `P`.

`P` is a compile-time parameter throughout: kernel `@localmem` sizes, launch geometry and loop bounds
are literals emitted by parse-time macros (one instantiation per `P`), never a runtime loop. See
[Degree and Basis](degree_and_basis.md).

---

## 2. Compute backends

| Backend | Status | Package-specific code | Verified |
| :--- | :--- | :--- | :--- |
| CPU (`KernelAbstractions.CPU`) | **Fully supported** — the default and the only backend exercised end-to-end | not needed | `CI.yml`: all 49 testsets |
| CUDA | **Coupled `step!`: yes, including domain boundaries and obstacles.** Both hybrid steppers run on `CuArray`s in 1D/2D/3D with the isothermal and `:pe` closures, inflow/outflow/wall faces, and sphere/cylinder/ellipsoid obstacles. They agree with the CPU to ≤ 3e-14 after several steps; at `P = 4` they are 11–15× faster than the native CPU path on one thread. `:cgl`/`:inertial`, LTS, Boris and Dougherty collisions also run on the device and agree with the CPU to round-off. IMEX runs with a device implicit solver (Gaussian elimination + Jacobi block sweeps, `P ≤ 4`) that converges to the same solution as the host's Gauss–Seidel-preconditioned GMRES for stage steps `c_dt · Ω ≲ 0.3`; at larger stage steps its Jacobi sweeps need many more than the default 30, and it warns when it stops early. The Coulomb operator accepts device pools: it runs on the host through persistent staging buffers and matches the host-array run to round-off. The kernels work with both KernelAbstractions 0.9 (CUDA.jl 6) and 0.10 | `ext/VlasovDGCUDAExt.jl`, `benchmark/gpu_kernels.jl` | **local-only**, RTX 5070, CUDA.jl 6.4.2, KA 0.9.45 — no GPU runner in CI; `test/test_gpu_backend.jl` skips when `CUDA.functional()` is false |
| AMDGPU / Metal / oneAPI | **KernelAbstractions-generic only.** The vendor extensions and their weak dependencies were removed in M42; bring your own vendor package and pass its backend | none shipped | untested — no CI coverage |

Consequence: `docs/src/performance.md` publishes CPU numbers from CI and marks device numbers
`local-only`. A device claim is never a CI pass/fail condition.

---

## 3. Physics capabilities

### 3.1 Per dimension

| Capability | 1D3V | 2D3V | 3D3V | Verified |
| :--- | :---: | :---: | :---: | :--- |
| Nodal GLL DG advection | ✓ | ✓ | ✓ | `test_freestream.jl`, `test_3d3v.jl` |
| Generalized Ohm's law + Dedner GLM | ✓ | ✓ | ✓ | `test_fields.jl`, `test_3d3v.jl` |
| Background field splitting $\mathbf B_0+\mathbf B_1$ | ✓ | ✓ | ✓ | `test_field_splitting.jl` |
| Poisson solver | ✓ | ✓ | ✓ | `test_poisson_multidim.jl` |
| Zhang–Shu positivity limiter | ✓ | ✓ | ✓ | `test_limiter.jl` |
| Subcell positivity limiter (`:subcell`) | ✓ | ✓ | ✓ | `test_phase18_trixi_sciml.jl` |
| SciML / `OrdinaryDiffEqLowOrderRK` bridge | ✓ | ✓ | ✓ | `test_phase18_trixi_sciml.jl` |
| Trixi `HybridFieldEquations` bridge | ✓ | ✓ | ✓ | `test_phase18_trixi_sciml.jl` |
| Dougherty collisions | ✓ | ✓ | ✓ | `test_collisions.jl` |
| Coulomb collisions | ✓ | ✓ | ✓ | `test_coulomb_collisions.jl` |
| Electron closure `:cgl` / `:inertial` | ✓ | ✓ | ✓ | `test_electron_closure.jl` |
| Immersed obstacles | — | ✓ | ✓ | `test_obstacles.jl`, `test_obstacle_shapes.jl` |
| Block-sparse velocity grid | ✓ | ✓ | ✓ | `test_sparse.jl`, `test_3d3v_memory_phase17.jl` |
| Decoupled velocity GLL degree `(Px, Pv)` | — | — | ✓ | `test_3d3v_memory_phase17.jl` |
| Spatial AMR + 2:1 mortars | — | ✓ | — | `test_coupled_amr.jl` |
| Curvilinear mapping | ✓ | ✓ | ✓ | `test_curvilinear.jl` |
| IMEX ARK steppers | ✓ | ✓ | — | `test_imex.jl` |
| CFL alleviation (LTS / Boris) | ✓ | ✓ | ✓ | `test_cfl_alleviation.jl`, `test_cfl_degree.jl` |
| Multi-species | ✓ | ✓ | ✓ | `test_multispecies_3d.jl` |

### 3.2 Electron models

| `electron_model` | Meaning | Requires | Verified |
| :--- | :--- | :--- | :--- |
| `:isothermal` (default) | Scalar $P_e = n T_e$; the pre-Phase-11 behaviour, bitwise unchanged | — | `test_electron_closure.jl`, `test_physics.jl` |
| `:adiabatic` | Scalar polytropic $P_e = T_e n^{\gamma_e}$ with sound speed $c_s = \sqrt{\gamma_e T_e}$ | `Te`, `gamma_e >= 1` | `test_electron_closure.jl`, `test_physics.jl` (`iaw` adiabatic) |
| `:pe` | Differentiate the `Pe` array carried on the fields | `Te` | `test_electron_closure.jl` |
| `:cgl` | Double-adiabatic tensor $\mathbf P_e$ with $P_{e\parallel}, P_{e\perp}$ | — | `test_electron_closure.jl` (mirror force 0.084 % at N = 32) |
| `:inertial` | Generalized Ohm's law plus $(m_e/n)\,\partial_t\mathbf J$ (1D Helmholtz / stage difference) | `electron_mass > 0`, else `ArgumentError` | `test_electron_closure.jl`, `test_physics.jl` (`whistler` inertial) |

### 3.3 Boundary conditions

| Condition | 1D | 2D faces | 3D faces | Verified |
| :--- | :---: | :---: | :---: | :--- |
| `PeriodicBoundary` | ✓ | ✓ | ✓ | `test_3d_boundaries.jl` |
| `InflowBoundary` | ✓ | ✓ | ✓ | `test_3d_boundaries.jl` |
| `OutflowBoundary` | ✓ | ✓ | ✓ | `test_3d_boundaries.jl` |
| `ConductingWallBoundary` | ✓ | ✓ | ✓ | `test_conducting_boundaries.jl`, `test_3d_boundaries.jl` |

All six 3D faces accept all four conditions through `DomainBoundaries3D`. See
[3D Space Physics & Obstacles](space_physics_obstacles.md).

### 3.4 Obstacles

| Shape | 2D | 3D | Verified |
| :--- | :---: | :---: | :--- |
| `SphericalObstacle` | ✓ | ✓ | `test_obstacles.jl`, `test_mini_magnetosphere.jl` |
| `CylindricalObstacle` | ✓ | ✓ | `test_obstacle_shapes.jl` |
| `EllipsoidalObstacle` | ✓ | ✓ | `test_obstacle_shapes.jl` |

---

## 4. Distributed execution

| Feature | Status | Verified |
| :--- | :--- | :--- |
| `MPI.jl` weak dependency | Loaded only when the user does `using MPI`; serial path is otherwise a no-op and bitwise unchanged | `test_mpi_ghost.jl`, `CI.yml` |
| `DomainPartition2D` + `HaloBuffer2D` | Supported; exchanges **field** faces only, legacy averaged-face path | `test_mpi_distributed.jl` |
| `DomainPartition3D` + `GhostExchange` | Supported; exchanges the neighbour's **interior trace** into the ghost planes | `test_mpi_ghost.jl` |
| Ranks exercised | 1, 2 and 4 | `mpi.yml` |
| `halo_begin` / `halo_wait` token API | Implemented; a skipped wait does not compile | `test_mpi_ghost.jl` |
| Deferred wait as a *performance* feature | **No.** Measured gain −6.5 % … +0.4 %; the exchange costs 2.4× the overlap window | `performance.md` §5.2, `benchmark/mpi_scaling.jl` |
| Host-staged pack/unpack | ~70 % of the exchange cost, pack-dominated | `benchmark/mpi_pack_split.jl` (**local-only**) |
| CUDA-aware MPI | **Not implemented** | n/a — blocked with the CUDA backend (§2) |
| Uneven splits (`Nx % Px != 0`) | **Not supported** by the compressed face buffers | n/a — M52c, open |
| VTK output | One file per rank; merging is not implemented | n/a — documented limitation |

See [Distributed MPI](distributed_mpi.md).

---

## 5. Vocabulary

The claim audit forbids the following phrasings anywhere under `docs/src/`, because each one has been
measured to be false:

| Forbidden | Use instead |
| :--- | :--- |
| *arbitrary-degree* | degree-parameterised, `P ∈ {2,3,4,5}` (§1) |
| *zero-allocation* | allocation independent of grid size and degree (see `performance.md` §5) |
| *still four-node* (as a statement about the current state) | `P = 4`-typed, with the symbol named |
| *batched 5×5 Gram* (as a shipped feature) | not implemented — see §2 |
| *launch-configuration helpers* | not implemented — see §2 |
| *device reductions* (as a shipped feature) | not implemented — see §2 |

The audit is executed by `docs/check_claims.jl` on every documentation build and as part of
`test/test_docs.jl`.
