# Support Matrix

This page is the **single source of truth** for what `LingXiaoBoltz.jl` supports. Every other page quotes
it rather than restating it, and `docs/check_claims.jl` verifies three things on every build:

1. no forbidden phrasing appears anywhere under `docs/src/` (see §5);
2. the degree contract published here matches the node counts for which kernels actually exist;
3. every row below has a non-empty `Verified:` cell naming a CI job, a test file, or `local-only`.

If you are about to add a capability claim to any page, add the row here first.

Cell markers:

- **`✓`**: validated on the `Simulation` / `step!` path against dispersion relations, convergence slopes, or discrete conservation laws on non-uniform states.
- **`exp`**: experimental standalone submodule API (`LingXiaoBoltz.<Submodule>`, not exported from top-level `LingXiaoBoltz` and not wired into `Simulation` / `step!`), or verified by self-consistency tests only.
- **`—`**: not implemented or not instantiated.

<!-- DEGREE_CONTRACT: 2,3,4,5 -->

---

## 1. Polynomial degree

`P` is the number of GLL nodes per dimension; the polynomial degree is `p = P - 1`. The default is
`P = 4`. **The supported range is `P ∈ {2,3,4,5}`.** `P = 6` is not a goal and is not instantiated:
the extra compile time and register pressure buy nothing the current physics needs. Only
`P = 4` runs in the `PrecompileTools` workload; other degrees are instantiated on demand.

| Layer | `P=2` | `P=3` | `P=4` | `P=5` | `P=6` | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Basis construction `gll_basis(Val(P), FT)` | ✓ | ✓ | ✓ | ✓ | ✓ | `test/test_basis_degree.jl` |
| 1D3V / 2D3V / 3D3V Vlasov RHS and stage kernels | ✓ | ✓ | ✓ | ✓ | — | `test/test_degree_simulation.jl` |
| Moment kernels (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_degree_simulation.jl` |
| Zhang–Shu limiter (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_limiter.jl` |
| Subcell positivity limiter (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_limiter.jl` |
| Moment-preserving positivity limiter (`:moment_preserving`, 1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_limiter.jl` |
| Grids, pools, Ohm's law, Faraday–GLM, Poisson | ✓ | ✓ | ✓ | ✓ | — | `test/test_degree_simulation.jl`, `test/test_poisson_multidim.jl` |
| Fixed-neutral BGK collisions (`NeutralBGK`) | ✓ | ✓ | ✓ | ✓ | — | `test/test_farley_buneman.jl` (`P ∈ {2,3,4,5}` conservation; `P = 4` temporal/FB) |
| Quasineutral E-region solver (`:quasineutral`, CPU periodic) | ✓ | ✓ | ✓ | ✓ | — | `test/test_farley_buneman.jl` (`P ∈ {2,3,4,5}` `step!` conservation in 1D/2D/3D; `P = 4` MMS/temporal/FB) |
| Boundary conditions (1D/2D/3D) | ✓ | ✓ | ✓ | ✓ | — | `test/test_3d_boundaries.jl` |
| Immersed obstacles | ✓ | ✓ | ✓ | ✓ | — | `test/test_obstacles.jl` |
| Magnetosphere–ionosphere coupling (`IonosphereConfig`, `IonosphereCoupler`, 3D3V CPU) | ✓ | ✓ | ✓ | ✓ | — | `test/test_ionosphere_coupling.jl` |
| Diagnostics, IO, VTK writers | ✓ | ✓ | ✓ | ✓ | — | `test/test_diagnostics.jl`, `test/test_io_simulation.jl` |
| Collisions (`DoughertyCollisionOperator`, `CoulombCollisionOperator` via `Simulation`) | ✓ | ✓ | ✓ | ✓ | — | `test/test_collisions.jl`, `test/test_coulomb_collisions.jl` |
| IMEX ARK steppers (`stepper = :imex_ark2`, `LingXiaoBoltz.IMEX`) | — | ✓ | ✓ | ✓ | — | `test/test_imex.jl`, `test/test_imex_degree.jl` |
| CFL alleviation (`stepper = :lts`, `:boris_strang`, `LingXiaoBoltz.CFLAlleviation`) | ✓ | ✓ | ✓ | ✓ | — | `test/test_cfl_alleviation.jl`, `test/test_cfl_degree.jl` |
| Curvilinear metrics and GCL (`LingXiaoBoltz.Curvilinear`) | — | exp | exp | exp | — | `test/test_curvilinear_degree.jl` |
| Multi-species ions (`species = [...]` in `Simulation` / `step!`) | ✓ | ✓ | ✓ | ✓ | — | `test/test_multispecies_3d.jl`, `test/test_parity_multispecies.jl`, `test/test_temporal_convergence.jl` |
| Precompile workload (`PrecompileWorkload.jl`) | — | — | exp | — | — | `test/test_precompile.jl` |

Every entry in the table above is parametric in the polynomial node count `P` (via `GLLBasis{P}`).

`P` is a compile-time parameter throughout: kernel `@localmem` sizes, launch geometry and loop bounds
are literals emitted by parse-time macros (one instantiation per `P`), never a runtime loop. See
[Degree and Basis](degree_and_basis.md).

---

## 2. Compute backends

| Backend | Status | Package-specific code | Verified |
| :--- | :--- | :--- | :--- |
| CPU (`KernelAbstractions.CPU`) | **Fully supported** — the default and the only backend exercised end-to-end | not needed | `CI.yml`: full CPU test suite |
| CUDA | **Full solver paths supported on device (`local-only`).** Hybrid steppers (`:ssprk3`, `:lowstorage_rk2`), implicit-midpoint Maxwell (`:implicit_midpoint`), 1D/2D/3D Poisson and `:quasineutral` (device `Krylov.gmres!` + cuBLAS + atomic global assembly), IMEX (`P ≤ 4` Jacobi block sweeps), LTS, Boris, `NeutralBGK` (relaxation + ETD2RK), `IonNeutralSource` (`ExosphereProfile` on device; closures stage spatial rate map), `Dougherty` (`conservative = true/false`), `Diagnostics`, open/wall/inflow BCs, and absorbing/`:thermal`/`:specular` obstacles all execute natively on `CuArray`s in 1D/2D/3D with zero full-VDF host staging. `CoulombCollisionOperator` accepts device pools and stages via persistent workspace buffers. Works with both KernelAbstractions 0.9 (CUDA.jl 6) and 0.10 | `LingXiaoBaseCUDAExt`, `benchmark/gpu_kernels.jl` | **local-only**, RTX 5070, CUDA.jl 6.4.2, KA 0.9.48 — no GPU runner in CI; `test/test_gpu_backend.jl` skips when `CUDA.functional()` is false |
| AMDGPU / Metal / oneAPI | **KernelAbstractions-generic only.** No vendor-specific extension is shipped; bring your own vendor package and pass its backend | none shipped | untested — no CI coverage |

Consequence: `docs/src/performance.md` publishes CPU numbers from CI and marks device numbers
`local-only`. A device claim is never a CI pass/fail condition.

---

## 3. Physics capabilities

### 3.1 Per dimension

| Capability | 1D3V | 2D3V | 3D3V | Verified |
| :--- | :---: | :---: | :---: | :--- |
| Nodal GLL DG advection | ✓ | ✓ | ✓ | `test_freestream.jl`, `test_convergence.jl`, `test_3d3v.jl` |
| Generalized Ohm's law + Dedner GLM | ✓ | ✓ | ✓ | `test_fields.jl`, `test_2d3v.jl`, `test_3d3v.jl` |
| Implicit Hall–Faraday solver (`field_solver = :implicit_midpoint`, CPU) | ✓ | ✓ | ✓ | `test_fields.jl`, `test_temporal_convergence.jl` |
| Background field splitting $\mathbf B_0+\mathbf B_1$ | ✓ | ✓ | ✓ | `test_field_splitting.jl` |
| Poisson solver | ✓ | ✓ | ✓ | `test_poisson_multidim.jl` |
| Fixed-neutral BGK collisions (`BGKCollisionOperator`, ETD2RK) | ✓ | ✓ | ✓ | `test_farley_buneman.jl` (stiff 1D/2D/3D `step!` & temporal convergence) |
| Photoionization / pickup-ion & charge-exchange sources (`IonNeutralSource`, `ExosphereProfile`) | ✓ | ✓ | ✓ | `test_ion_sources.jl` (exact exponential 1D/2D/3D `step!` & decoupled `Pv`) |
| Collisional electron Pedersen/Hall Ohm (`nu_en`, `un`) | ✓ | ✓ | ✓ | `test_farley_buneman.jl` (1D/2D/3D non-uniform Ohm + 1D/2D/3D `step!`) |
| Quasineutral electrostatic stepper (`:quasineutral`) | ✓ | ✓ | ✓ | `test_farley_buneman.jl` (1D/2D/3D `step!` temporal & MMS; 1D/2D FB dispersion) |
| Zhang–Shu positivity limiter | ✓ | ✓ | ✓ | `test_limiter.jl` |
| Subcell positivity limiter (`:subcell`) | ✓ | ✓ | ✓ | `test_limiter.jl` |
| Moment-preserving positivity limiter (`:moment_preserving`) | ✓ | ✓ | ✓ | `test_limiter.jl` |
| Dougherty collisions (`collisions = DoughertyCollisionOperator(...)`) | ✓ | ✓ | ✓ | `test_collisions.jl`, `test_coulomb_collisions.jl` |
| Coulomb collisions (`species = [...]`, `collisions = CoulombCollisionOperator(...)`) | ✓ | ✓ | ✓ | `test_coulomb_collisions.jl` |
| Electron closure `:cgl` / `:inertial` | ✓ | ✓ | ✓ | `test_electron_closure.jl` |
| Immersed obstacles | — | ✓ | ✓ | `test_obstacles.jl`, `test_obstacle_shapes.jl` |
| Magnetosphere–ionosphere coupling (`IonosphereCoupler`) | — | — | ✓ | `test_ionosphere_coupling.jl` |
| Block-sparse velocity pool (`sparse = true`) | ✓ | ✓ | ✓ | `test_sparse.jl`, `test_lowstorage_rk.jl`, `test_io_simulation.jl` |
| Dynamic velocity halo activation / pruning (`adapt_sparse = true`) | ✓ | ✓ | ✓ | `test_sparse.jl`, `test_3d3v_memory.jl` |
| Decoupled velocity GLL degree `(Px, Pv)` | — | ✓ | ✓ | `test_2d3v.jl`, `test_3d3v_memory.jl` |
| Curvilinear mapping (`LingXiaoBoltz.Curvilinear`; 2D metric + x-advection, 3D metric only) | — | exp | exp | `test_curvilinear.jl` |
| IMEX ARK steppers (`stepper = :imex_ark2`) | ✓ | ✓ | — | `test_imex.jl`, `test_imex_degree.jl` |
| CFL alleviation (`stepper = :lts` in 1D/2D; `:boris_strang` in 1D/2D; standalone 3D Boris rotation) | ✓ | ✓ | exp | `test_cfl_alleviation.jl`, `test_cfl_degree.jl`, `test_magnetosphere_2d.jl` |
| Multi-species ions (`species = [...]`) | ✓ | ✓ | ✓ | `test_multispecies_3d.jl`, `test_parity_multispecies.jl`, `test_temporal_convergence.jl` |

### 3.2 Electron models

| `electron_model` | Meaning | Requires | Verified |
| :--- | :--- | :--- | :--- |
| `:isothermal` (default) | Scalar $P_e = n T_e$ | — | `test_electron_closure.jl`, `test_physics.jl` |
| `:adiabatic` | Scalar polytropic $P_e = T_e n^{\gamma_e}$ with sound speed $c_s = \sqrt{\gamma_e T_e}$ | `Te`, `gamma_e >= 1` | `test_electron_closure.jl`, `test_physics.jl` (`iaw` adiabatic) |
| `:pe` | Dynamic scalar pressure $\partial_t P_e + \mathbf u_e\cdot\nabla P_e + \gamma_e P_e(\nabla\cdot\mathbf u_e) = (\gamma_e-1)\eta J^2$ | `Te`, `gamma_e >= 1` | `test_electron_closure.jl` |
| `:cgl` | Double-adiabatic tensor $\mathbf P_e$ with $P_{e\parallel}, P_{e\perp}$ and optional firehose/mirror isotropization (`cgl_isotropization_rate`) | — | `test_electron_closure.jl` (mirror force 0.084 % at N = 32; firehose/mirror clamping) |
| `:inertial` | Generalized Ohm's law plus $(m_e/n)\,\partial_t\mathbf J$ (1D/2D/3D curl-curl Helmholtz solve) | `electron_mass > 0`, else `ArgumentError` | `test_electron_closure.jl`, `test_physics.jl` (`whistler` inertial) |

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
| `CylindricalObstacle` | ✓ | ✓ | `test_obstacle_shapes.jl`, `test_obstacles.jl` |
| `EllipsoidalObstacle` | ✓ | ✓ | `test_obstacle_shapes.jl`, `test_obstacles.jl` |

All three shapes support `field_bc ∈ (:conducting, :superconducting, :dielectric, :insulating)` in 2D3V and 3D3V (CPU and KernelAbstractions device kernels), where `:insulating` solves $\nabla^2 \mathbf{E} = 0$ inside the obstacle via matrix-free GLL spectral-element PCG (`test/test_obstacles.jl`, `test/test_cpu_kernels.jl`).

---

## 4. Distributed execution

| Feature | Status | Verified |
| :--- | :--- | :--- |
| `MPI.jl` weak dependency | Loaded only when the user does `using MPI`; serial path is otherwise a no-op and bitwise unchanged | `test_mpi_ghost.jl`, `CI.yml` |
| `DomainPartition2D` / `DomainPartition3D` + `GhostExchange` | Supported in 2D3V and 3D3V; exchanges the neighbour's **interior trace** into the ghost planes | `test_mpi_ghost.jl` |
| Ranks exercised | 1, 2 and 4 | `mpi.yml` |
| `halo_begin` / `halo_wait` token API | Implemented; a skipped wait does not compile | `test_mpi_ghost.jl` |
| Deferred wait as a *performance* feature | **No.** Measured gain −6.5 % … +0.4 %; the exchange costs 2.4× the overlap window | `performance.md` §5.2, `benchmark/mpi_scaling.jl` |
| Host-staged pack/unpack | Threaded contiguous velocity-fiber kernels (`Polyester.@batch`, `0 B` allocs, skips non-MPI faces, supports decoupled `(Px, Pv)`) | `test_mpi_ghost.jl`, `benchmark/mpi_pack_split.jl` (**local-only**) |
| Device pack/unpack & GPU-aware MPI | Implemented (`GhostExchange` packs/unpacks faces directly on device and supports `gpu_aware_mpi = false \| true \| :auto`) | `test_gpu_backend.jl` (**local-only**; `gpu_aware_mpi = true` depends on CUDA-aware MPI runtime support) |
| Uneven splits (`Nx % Px != 0`) | **Not supported** by the compressed face buffers | n/a — unsupported limitation |
| Parallel VTK output (`.pvtr`) | Supported via `write_pvtr_fields` / `write_vtk_fields(path, sim)` on partitioned 2D and 3D runs | `test_mpi_ghost.jl` |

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

---

## 6. Current Limitations

This section consolidates the architectural, physical, numerical, and backend boundaries of `LingXiaoBoltz.jl`.

### 6.1 Physical model & closure scope

- **No kinetic electrons or electromagnetic displacement current:** Electromagnetic runs use the non-relativistic hybrid approximation (kinetic Vlasov ions coupled to fluid electrons via Generalized Ohm's law and Faraday's law, omitting $\partial_t \mathbf{E}$ and light waves). Kinetic electrons are supported only in single-species electrostatic setups (`:poisson_rk2` or frozen-field `:vlasov_rk3` with appropriate `qm`).
- **Quasineutral E-region solver (`:quasineutral`) constraints:** Requires periodic boundaries on all active spatial axes (`periodic_x = true`, etc.), collisional magnetized electrons (`nu_en > 0` and `electron_mass > 0`), scalar electron pressure closures (`:isothermal`, `:adiabatic`, or `:pe`), 3-register storage (`low_storage = false`), and single-process execution (`partition === nothing`, supported on both host `Array`s and device arrays).
- **Prescribed neutral background:** `BGKCollisionOperator` relaxes ions against a fixed neutral Maxwellian with constant $(n_n, \mathbf{u}_n, T_n)$ and requires 3-register hybrid or `:quasineutral` stepping (`low_storage = false`, not compatible with `:poisson_rk2`), while `IonNeutralSource` adds spatially varying photoionization and resonant charge-exchange sources (e.g. `ExosphereProfile`). Self-consistent neutral fluid evolution and inelastic multi-species chemistry are not modeled.
- **External background electric field (`E0`):** Nonzero `E0` is supported only with `stepper = :quasineutral` or 1D `stepper = :vlasov_rk3`.

### 6.2 Discretization, geometry & phase-space memory

- **Uniform Cartesian meshes on `Simulation` / `step!`:** Main-driver simulations use uniform Cartesian elements; complex internal boundaries are represented via immersed volume-penalized obstacles (`SphericalObstacle`, infinite-length `CylindricalObstacle`, `EllipsoidalObstacle`) rather than body-fitted meshes. `LingXiaoBoltz.Curvilinear` provides standalone 2D/3D metric/GCL kernels and 2D spatial advection only (no 1D mapping, no 3D advection, unwired from `Simulation` and `FieldSolver`), and spatial adaptive mesh refinement (AMR) is not implemented.
- **Compile-time degree range (`P ∈ {2,3,4,5}`) and 2D/3D decoupled `Pv`:** Vlasov, moment, and limiter kernels are macro-instantiated only for `P ∈ {2,3,4,5}` (`P = 6` is not instantiated). Decoupled velocity node counts (`2 <= Pv <= P`) are supported in 2D3V and 3D3V; 1D3V pools require `Pv = P`.
- **Dynamic block-sparse adaptation (`adapt_sparse = true`):** Constructing `Simulation(...; sparse = true, adapt_sparse = true, adapt_interval = 1, f_spawn = 1e-6, f_prune = 1e-8)` automatically activates adjacent halo blocks before `step!` and prunes empty blocks after `step!`, tracking pruned mass in `sim.metadata["pruned_mass"]` (single-rank CPU/host-staged; not yet supported with distributed MPI `partition`). Dropping blocks below $f_{\text{prune}}$ truncates tenuous suprathermal tails unless thresholds are tuned below the beam density.
- **6D Eulerian scaling:** Full 3D3V simulations discretize six dimensions directly; even with `Float32` distributions, `:lowstorage_rk2`, block sparsity, and `Pv = 2`, memory capacity limits spatial and velocity grid counts relative to particle-in-cell methods (see [Performance](performance.md) §3).

### 6.3 Standalone experimental submodules (`exp`) and stepper scope

- **Curvilinear mapping (`LingXiaoBoltz.Curvilinear`):** Standalone 2D/3D metric/GCL kernels and 2D spatial advection only (not re-exported from top-level `LingXiaoBoltz` and unwired from `Simulation` / `step!`).
- **IMEX, LTS & Boris steppers (`:imex_ark2`, `:lts`, `:boris_strang`):** Wired into `Simulation` / `step!` on dense single-species grids (`low_storage = false`, `Pv == P`, no `BGKCollisionOperator`, no distributed `partition`). `:imex_ark2` supports 1D3V/2D3V with `P ∈ {3,4,5}`; `:lts` supports 1D3V/2D3V; `:boris_strang` supports 1D3V (3D Boris rotation remains standalone in `LingXiaoBoltz.CFLAlleviation`).

### 6.4 Compute backends, MPI & I/O

- **GPU execution caveats:** `CUDA.jl` support is verified locally (no GPU runner in CI), and `CUDA.jl` 6 pins `KernelAbstractions` to `0.9.x`. On device arrays, the IMEX implicit velocity stage is restricted to `P ≤ 4` Jacobi block sweeps (accurate for `c_dt · Ω ≲ 0.3`, vs. Gauss–Seidel-preconditioned GMRES on the host), `CoulombCollisionOperator` stages via persistent host buffers, and `IonosphereCoupler` and `adapt_sparse = true` remain host-staged. AMDGPU, Metal, and oneAPI have no vendor extensions or CI coverage.
- **Distributed MPI (`DomainPartition2D` / `DomainPartition3D` + `GhostExchange`):** Supported in 2D3V and 3D3V; requires even element divisibility along every partitioned axis (`Nx % Px == 0`, `Ny % Py == 0`, `Nz % Pz == 0`) and identical face velocity-block layouts across neighboring ranks (dynamic `adapt_sparse = true` with MPI is rejected with `ArgumentError`); packs and unpacks face traces via contiguous velocity-fiber kernels on host (`0 B` allocation) or device (`dev_send`/`dev_recv`, supporting decoupled `(Px, Pv)` and `gpu_aware_mpi`); writes parallel `.pvtr` collection files plus per-rank `.vtr` pieces via `write_vtk_fields` / `write_pvtr_fields` (see [Distributed MPI](distributed_mpi.md)).
