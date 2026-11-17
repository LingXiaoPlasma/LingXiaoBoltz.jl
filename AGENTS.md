# AGENTS.md — AI Development Guidelines for VlasovDG.jl

`VlasovDG.jl` is a nodal Gauss–Lobatto–Legendre (GLL) discontinuous Galerkin solver for hybrid kinetic-ion / fluid-electron Vlasov–Maxwell and electrostatic Vlasov–Poisson plasmas in 1D3V, 2D3V, and 3D3V (`P ∈ {2,3,4,5}`).

Every agent session working in this repository must follow the rules below.

---

## 1. Single Public Simulation Path

- The user-facing simulation path is `Simulation` (`src/simulation/Simulation.jl`) → `step!` / `run_simulation!` → `TimeIntegration` (`src/numerics/TimeIntegration.jl`).
- A capability is **not** implemented until a user can configure and advance it through `Simulation` and `step!`. Standalone kernels, parallel state containers, or adapter modules that `step!` never calls do not count as shipped features.

---

## 2. Capability Tiers & Support Matrix Contract

Every module and feature belongs to one of three tiers:

- **`(a)` Validated on `step!` (`✓` in `docs/src/support_matrix.md`)**: Reachable from `Simulation` / `step!` **and** verified against physics or numerical analysis on non-trivial states:
  - analytical or `PlasmaBO` linear dispersion frequencies and growth/damping rates (`test/physics/`, `test/test_landau_damping.jl`),
  - multi-resolution spatial or temporal convergence slopes (`test/test_convergence.jl`, `test/test_temporal_convergence.jl`), or
  - discrete conservation laws and exact identities on non-uniform, non-symmetric states (`test/test_stepper_integrity.jl`, `test/test_electron_closure.jl`).
- **`(b)` Experimental (`exp` in `docs/src/support_matrix.md`)**: Standalone kernels or parallel APIs not wired into `Simulation` / `step!`, or features with self-consistency tests only. Symbols belonging only to `(b)` modules stay inside their submodule (`VlasovDG.IMEX.*`, `VlasovDG.Collisions.*`, etc.) and **must not** be re-exported from top-level `src/VlasovDG.jl`.
- **`(c)` Toy, facade, or superseded duplicate (delete)**: Code whose name promises physics it does not evolve, in-memory mocks posing as distributed runtime support, controllers without error estimators, or older kernels left beside their replacements. Delete `(c)` code, its exports, its tests, and its doc claims outright.

`✓` in `docs/src/support_matrix.md` strictly means **`(a)`**. Never mark a `(b)` or partial capability `✓`.

### Baseline Module Triage (Keep in Sync as Cleanup PRs Land)

- **`(a)` Core `step!` path**: `core/*` (`BasisGLL`, `Grids`, `Workspace`, `Normalization`, `BackendServices`, `TimerUtils`), `kernels/*` (`KernelsVlasov`, `KernelsVlasov2D`, `KernelsVlasov3D`, `KernelsVlasovCPU`, `KernelsMoments`, `KernelsLimiter`), `fields/*` (`FieldSolver`, `FieldKernels`, `ElectronClosure`, `PoissonSolvers`, `FieldSplitting`), `physics/Boundaries.jl`, `physics/Obstacles.jl`, `numerics/TimeIntegration.jl`, `simulation/*` (`Simulation`, `Diagnostics`, `IO`, `PrecompileWorkload`), and `GhostExchange` / `DomainPartition3D` / `DistributedHaloExchange` in `parallel/DistributedDomain.jl` (+ `ext/VlasovDGMPIExt.jl` ghost exchange).
  - *Known wiring caveat*: `Simulation(...; sparse = true)` allocates via `BlockSparse`, but `step!` does **not** call `activate_halo_blocks!` or `prune_empty_blocks!`; dynamic velocity adaptation is currently `(b)`.
- **`(b)` Experimental / standalone (do not export from top-level `VlasovDG`)**:
  - `numerics/IMEX.jl` (standalone 1D3V/2D3V ARK steppers; not selectable via `Simulation`),
  - `numerics/CFLAlleviation.jl` (standalone LTS velocity-shell and Boris steppers),
  - `physics/Collisions.jl` (Dougherty and Coulomb operators; not wired into `Simulation`/`step!`),
  - `physics/MultiSpecies.jl` (separate `MultiSpeciesState` and `step_multispecies_*!` API outside `Simulation`),
  - `numerics/Curvilinear.jl` (2D/3D metric/GCL kernels and 2D spatial advection `curvilinear_vlasov_x_advection_2d!`; no 1D mapping, no 3D advection, unwired from `Simulation` and `FieldSolver`),
  - `parallel/BlockSparse.jl` dynamic halo activation, pruning, and compaction helpers.
- **`(c)` Scheduled for deletion (do not extend, copy, or build upon)**:
  - `numerics/SpatialAMR.jl` and the `amr = true` / `QuadtreeGrid2D` branch in `src/simulation/Simulation.jl` (`step!` advances fields with fixed `dt = 0.01`, forward-Euler `E -= dt * J`, `+x` `Ey -> dBz` mortars only, and never evolves `pool.f`),
  - Legacy 2D field-only halo path in `parallel/DistributedDomain.jl` (`HaloBuffer2D`, `SimulatedMPIComm`, `SimulatedMPIRequest`, `nonblocking_exchange_halos!`, `overlap_halo_exchange!`, `mpi_exchange_halos!`, `measure_phase_space_throughput`) and its `ext/VlasovDGMPIExt.jl` methods, superseded by `GhostExchange`,
  - `curvilinear_spatial_advection_rhs_2d!` in `numerics/Curvilinear.jl` (volume divergence only, zero inter-element surface fluxes; superseded by `curvilinear_vlasov_x_advection_2d!`),
  - `numerics/AdaptiveTimeStepping.jl` (`PIDTimeStepController` / `step_adaptive!` regulates `dt / dt_cfl` with no truncation-error estimate, lagging `step!`'s direct `compute_vlasov_dt`).

---

## 3. Workflow: Investigate First

1. **Feasibility report before code**: Design and integration questions require a read-only investigation before editing `src/`. Check array layouts, memory footprint, CFL/stability limits, `Simulation`/`step!` integration points, and overlap with existing modules.
2. **"Not feasible" or "not worth it" is an acceptable outcome**: If a blocking premise fails (for example, an external library cannot host 6D phase-space pools or adds overhead without capability gain), report the finding and stop. Do not build standalone wrappers around a failed premise.
3. **Issues and prompts are questions, not checklists**: Work from concrete physical or numerical problems and resolve blocking questions first. Do not treat "Phase N" feature tables or unedited agent-generated text as specifications.

---

## 4. Acceptance Criteria

Every feature or fix must meet outcome-based criteria:

- **Wired into `Simulation` / `step!`**: Reachable from the main simulation driver, with invalid option combinations throwing `ArgumentError` rather than silently degrading.
- **Reproduces a known result**: Verified end-to-end against an analytical formula, dispersion root, or convergence order.
  - Run smooth convergence and linear wave/instability rate fits at the CFL step (`compute_vlasov_dt`) with **`apply_limiter = false`** (`use_limiter = false`). Positivity limiters clip unstable or under-resolved runs into bounded wrong answers and reduce smooth temporal/spatial order.
- **Superseded code deleted**: Remove replaced functions, types, exports, tests, and docs in the same PR.
- **Dependency discipline**: Do not add a package to `[deps]` in `Project.toml` without measuring and reporting `using VlasovDG` load time and precompile time before and after. Put optional hardware/MPI integrations in `[weakdeps]` + `ext/`, and test-only packages in `[extras]` / `[targets]`.

---

## 5. Banned Patterns

- **Parallel implementations**: Never add a second metric path, field stepper, mortar/halo exchanger, or simulation state alongside an existing one.
- **Unreachable top-level exports**: Never `export` symbols from `src/VlasovDG.jl` that are not part of the `Simulation` / `step!` workflow (including internal `*_kernel!` functions or standalone `(b)` prototypes).
- **Constant- or trivial-state tests as feature verification**:
  - `f ≡ const` checks free-stream metric/stencil cancellation only; inter-element fluxes and neighbor lookups vanish on constant states.
  - Zero velocity, uniform `E`/`B`, or symmetric pulses hide swapped neighbors, missing surface penalties, and broken stage coupling.
  - Documentation code blocks must use real, current function signatures — syntax-only parsing (`Meta.parseall`) is not enough.
- **Multi-topic "Phase N" PRs**: Keep each PR scoped to a single bug fix, a single `(c)` removal, or a single coherent capability.

---

## 6. Bug-Fault Testing

Tests must fail when the code is wrong. When adding or revising tests for DG operators, fluxes, boundaries, collisions, or time steppers, verify fault sensitivity on non-uniform states by temporarily injecting plausible bugs (and reverting them before committing):

1. **Swap neighbor indices** (e.g., `+x` and `-x` rows `neighbors[1, b]` ↔ `neighbors[2, b]`);
2. **Drop an inter-element surface / SAT penalty term**;
3. **Flip a sign** in Lorentz acceleration, Ohm's law (`J × B`, `∇P_e`), or upwind dissipation;
4. **Break stage coupling** (freeze `E` or moments across Runge–Kutta stages).

If a test still passes under any relevant fault above, rewrite the test so it catches the fault, or delete the test if it duplicates a stronger check.

---

## 7. Pull Request Evidence & Independent Review

- **Disclose gaps upfront**: Every PR description must explicitly list:
  1. what is **stubbed** or restricted (dimensions, boundary conditions, electron models, `P` values, GPU/MPI support),
  2. what is **unwired** from `Simulation` / `step!`, and
  3. what remains **untested** or untestable by the automated suite.
- **Commands and verbatim output**: Provide the exact commands run and paste raw terminal output (test counts, fitted slopes/rates, `@allocated` bytes, timings) rather than prose summaries.
- **Independent adversarial review**: Review must be performed by a separate agent or fresh session prompted specifically to look for **code that passes its tests while being physically or numerically wrong** (swapped indices, missing surface fluxes, first-order splitting labeled higher-order, limiter masking super-CFL instability, documentation claims stronger than test assertions).

---

## 8. Repository Verification & Infrastructure Notes

- **Shell quoting on Windows PowerShell**: Escape double quotes inside `julia -e "..."` as `` `" `` (for example, `julia --project=. -e "include(\`"test/test_fields.jl\`")"`), or use single-quoted `-e '...'` strings when no PowerShell variable interpolation is needed.
- **Iterate with targeted test files** before running the full suite:
  ```powershell
  julia --project=. -e "using Test, VlasovDG; include(\`"test/test_stepper_integrity.jl\`")"
  ```
- **Physics & numerical correctness suites**:
  - Linear dispersion & instability decks: `julia --project=. test/test_physics.jl` and `julia --project=. test/test_landau_damping.jl`
  - Spatial `h`/`p` convergence: `julia --project=. test/test_convergence.jl`
  - Coupled temporal convergence: `julia --project=. test/test_temporal_convergence.jl`
  - Non-uniform stepper invariants: `julia --project=. test/test_stepper_integrity.jl`
  - Allocation & inference checks: `test/test_allocations.jl`, `test/test_alloc_scaling.jl`, `test/jet_check.jl`
- **Documentation consistency gates** (`julia --project=. test/test_docs.jl`):
  These scripts verify **internal consistency only**, never physical correctness:
  - `docs/check_claims.jl`: forbidden phrasing, `DEGREE_CONTRACT`, and non-empty `Verified` cells in `docs/src/support_matrix.md`.
  - `docs/check_pages.jl`: `@autodocs` module list in `docs/src/api.md` must match `using .<Submodule>` lines in `src/VlasovDG.jl`; `pages` in `docs/make.jl` must match `docs/src/**/*.md`.
  - `docs/check_api_coverage.jl` & `test/test_docs.jl`: every exported symbol requires a docstring (when unexporting `(b)` symbols, update `docs/src/api.md` `@docs` blocks and the export-count guard in `test/test_docs.jl`).
  - `docs/check_tables.jl`: file paths in `docs/src/numerical_verification.md` §8 and `benchmark/*.jl` must match.
  - `docs/check_figures.jl`: hashes source files listed in `docs/figures.toml` (including `src/numerics/Curvilinear.jl` and `examples/*.jl`) and `test/reference_fingerprints.jl`. Editing a tracked source file requires regenerating the affected figure manifest entry (`docs/generate_figures.jl`, `docs/generate_capability_figures.jl`, or `docs/generate_deck_figures.jl`).
- **CI workflows (`.github/workflows/`)**:
  - `CI.yml` enforces `Runic.jl` formatting on `.jl` files, runs `Pkg.test()`, and runs `test/test_docs.jl` + `docs/check_figures.jl`.
  - `mpi.yml` invokes specific test and example filenames directly (`test_mpi_ghost.jl`, `test_mpi_distributed.jl`, `test_coupled_amr.jl`, `demo_mpi_partition_3d.jl`); update `mpi.yml` and `test/runtests.jl` together whenever removing obsolete test files.
