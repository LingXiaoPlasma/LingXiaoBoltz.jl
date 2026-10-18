# VlasovDG.jl: Phase 7 Architecture & Implementation Plan

**Scope:** Standardized Performance Benchmarking (`BenchmarkTools.jl` & `AirspeedVelocity.jl`), CI Performance Tracking, Documentation Restructuring (Physical Validations vs Performance Benchmarks), and Pristine 1D/2D Step-by-Step Runnable Demonstrations  
**Timeline:** Milestones 20–22  
**Status:** Completed (Milestones 20, 21, and 22 fully implemented & verified)  
**Location:** [plans/PHASE7_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE7_PLAN.md)  
**Related Documents:** [plans/PHASE1_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE1_PLAN.md) | [plans/PHASE2_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE2_PLAN.md) | [plans/PHASE3_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE3_PLAN.md) | [plans/PHASE4_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE4_PLAN.md) | [plans/PHASE5_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE5_PLAN.md) | [plans/PHASE6_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE6_PLAN.md) | [plans/PROGRESS_SUMMARY.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PROGRESS_SUMMARY.md)

---

## 1. Executive Vision & Problem Statement

### 1.1 Motivation from Phase 6 Review
Following the completion of Phase 6, three critical areas require architectural refinement:

1. **Clarifying Performance Benchmarks vs Physical Validations:**
   - In scientific computing, "benchmarks" frequently refers to computational performance (throughput, memory allocation, scaling, MDOF/s).
   - In `docs/src/benchmarks.md`, physical verification problems (GEM reconnection, bow shock rippling, PlasmaBO dispersion) were mixed under the title "benchmarks".
   - We must cleanly decouple **Physical Validations** (physics accuracy, dispersion relations, conservation laws) from **Performance Benchmarking** (wall-clock time, allocations, scaling with `BenchmarkTools.jl` and `AirspeedVelocity.jl`).
   - The `benchmark/` folder should be the dedicated home for all performance benchmark suites.

2. **Automated Continuous Performance Benchmarking with `AirspeedVelocity.jl`:**
   - To prevent performance regressions as new features are merged, we need automated CI tracking.
   - `AirspeedVelocity.jl` standardizes performance comparison across git commits and pull requests, generating comparative benchmark tables and plots.

3. **High-Fidelity 1D & 2D Demonstrations with Unambiguous Physics:**
   - Inspecting the automated Phase 6 plots revealed that running complex 3D global simulations (like 3D mini-magnetospheres or 3D lunar wakes) with only 2–20 coarse steps produces under-resolved, transient results that obscure the underlying physics (e.g., shock fronts not yet formed, grid-scale reconnection transients).
   - Rather than attempting costly or under-resolved 3D runs in automated docs, we focus on **clean, working 1D and 2D physics demonstrations** that run in $< 5-10\text{ seconds}$ on CPU while producing crystal-clear, textbook-grade physical signatures:
     - **Velocity space rotation & gyration** (circular orbits, energy conservation).
     - **Circularly polarized Alfvén wave propagation** (exact non-linear transverse helix).
     - **1D hybrid shock tube / collisionless shock** (steep density & magnetic jumps).
     - **2D plasma flow past a cylindrical obstacle** (clean 2D bow shock standoff, magnetic draping, and downstream wake cavity).

4. **Runnable In-Documentation Step-by-Step Tutorials:**
   - Replace the awkward temporary batch generator note in `docs/src/visualization.md` with **integrated, runnable demonstration pages**.
   - Each demonstration in the VitePress documentation will contain:
     - Physical problem statement and governing equations.
     - Self-contained, copy-pasteable Julia code snippet.
     - Corresponding high-resolution `CairoMakie` plot displayed right in the document.
     - Physical interpretation of features seen in the visualization.

5. **Simulation Architecture & Formatted Timings with `TimerOutputs.jl` (Trixi.jl Style):**
   - In modular scientific frameworks like `Trixi.jl`, problems are constructed by cleanly separating:
     - **Problem & Boundary Definition:** Geometry, initial equilibria, physical parameters, boundary conditions, and immersed obstacles.
     - **Solver Configuration:** Basis polynomial degree, spatial/velocity discretization, time stepper (`:ssprk3`, `:lowstorage_rk2`), limiter settings, and subcycling parameters.
     - **Execution Driver (`run_simulation!`):** Advances the simulation, manages callbacks/monitoring, and profiles computational sub-stages.
   - Using [`TimerOutputs.jl`](https://github.com/KristofferC/TimerOutputs.jl), we instrument all simulation stages (`"Vlasov DG RHS"`, `"Positivity Limiter"`, `"Moment Reductions"`, `"Field Solver"`, `"Faraday Subcycling"`, `"Boundaries"`, `"IO"`) to provide automated, hierarchical ASCII performance breakdowns at the end of every simulation run.

```mermaid
mindmap
  root((Phase 7 Pillars))
    Pillar 1: Performance Benchmarking
      benchmark/benchmarks.jl with BenchmarkTools SUITE
      AirspeedVelocity.jl CI Workflow (.github/workflows/benchmarks.yml)
      Throughput Metrics (MDOF/s, Memory Reduction, Speedup)
      docs/src/performance.md Documentation Page
    Pillar 2: Trixi-Style Architecture & Timings
      TimerOutputs.jl Section Instrumentation
      Separated Problem & Solver Setup
      Unified run_simulation! Driver
      Formatted ASCII Timing Breakdown Tables
    Pillar 3: Pristine 1D/2D Physics
      Velocity Space Rotation f(vx, vy)
      Circularly Polarized Alfven Wave Helix
      1D Hybrid Shock Tube Formation
      2D Flow Past Cylindrical Obstacle (Shock + Wake)
    Pillar 4: Documentation Restructuring
      docs/src/benchmarks.md -> docs/src/physical_validations.md
      New docs/src/demos/ Tutorial Suite
      Step-by-Step Code + Live Figures
      Cleaned docs/src/visualization.md
```

---

## 2. Milestone 20: Standardized Performance Benchmarking with `BenchmarkTools.jl` & `AirspeedVelocity.jl`

Milestone 20 establishes a rigorous, reproducible performance benchmarking suite and continuous CI performance tracking.

### 2.1 Refactoring `benchmark/benchmarks.jl` into Standard `BenchmarkGroup`
`AirspeedVelocity.jl` expects a top-level `BenchmarkGroup` called `SUITE` inside `benchmark/benchmarks.jl`:

```julia
using BenchmarkTools
using VlasovDG
using KernelAbstractions

const SUITE = BenchmarkGroup()

# 1. 1D3V Vlasov Kinetic Core
SUITE["vlasov_1d"] = BenchmarkGroup()
for stepper in [:ssprk3, :lowstorage_rk2]
    SUITE["vlasov_1d"][string(stepper)] = @benchmarkable step!(sim; dt = 0.005) setup = ...
end

# 2. 2D3V Vlasov Kinetic Core
SUITE["vlasov_2d"] = BenchmarkGroup()
for stepper in [:ssprk3, :lowstorage_rk2]
    SUITE["vlasov_2d"][string(stepper)] = @benchmarkable step!(sim2d; dt = 0.005) setup = ...
end

# 3. Moment Reductions
SUITE["moments"] = BenchmarkGroup()
SUITE["moments"]["1d"] = @benchmarkable compute_moments!(...)
SUITE["moments"]["2d"] = @benchmarkable compute_moments_2d!(...)

# 4. Field Solvers & Subcycling
SUITE["field_solver"] = BenchmarkGroup()
SUITE["field_solver"]["1d_subcycle"] = @benchmarkable solve_fields_subcycled!(...)
SUITE["field_solver"]["2d_glm"] = @benchmarkable solve_fields_2d!(...)

# 5. Block-Sparse Memory Operations
SUITE["sparse_pool"] = BenchmarkGroup()
SUITE["sparse_pool"]["activate_halo"] = @benchmarkable activate_halo_blocks!(...)
SUITE["sparse_pool"]["prune_blocks"]  = @benchmarkable prune_empty_blocks!(...)
```

### 2.2 Continuous Benchmarking CI Workflow (`.github/workflows/benchmarks.yml`)
Configure GitHub Actions to automatically run `AirspeedVelocity.jl` on PRs and main commits:
- Runs `AirspeedVelocity.jl` against the target commit and the base branch (`main`).
- Generates markdown performance comparison tables and plots.
- Posts benchmark regression/speedup reports directly to the pull request or as job artifacts.
- Alerts developers if critical kernel throughput degrades by $> 10\%$.

### 2.3 Performance Documentation Page (`docs/src/performance.md`)
Create a dedicated page in VitePress documenting:
- Mathematical definition of computational throughput in MDOF/s:
  $$\text{Throughput} = \frac{N_{\text{elements}} \times (p+1)^{D_{\text{phase}}}}{\Delta t_{\text{wallclock}}}$$
- Comparative memory and speedup table between standard SSP-RK3 and Low-Storage RK2.
- Scaling curves and advice for memory-constrained simulations.

---

## 3. Milestone 21: Trixi-Style Simulation Architecture, `TimerOutputs.jl` Profiling, and Pristine 1D/2D Demonstrations

Milestone 21 integrates structured problem setup and execution workflows, instruments internal kernels with `TimerOutputs.jl`, and replaces under-resolved 3D demo attempts with fast, textbook-quality 1D and 2D demonstrations that execute reliably in $< 10\text{ seconds}$ and produce pristine physical visualizations.

### 3.1 Trixi-Style Simulation Architecture & `TimerOutputs.jl` Profiling
Following the design principles of modern Julia differential equation and PDE frameworks (such as `Trixi.jl`), simulation scripts should clearly separate configuration from time execution:

1. **Problem Definition:** Geometry, initial condition equations, domain boundaries, background fields ($\mathbf{B}_0$), and immersed obstacles are defined declaratively.
2. **Solver Configuration:** GLL nodal basis, time stepper (`:ssprk3` or `:lowstorage_rk2`), limiter flags, and Faraday subcycle counts.
3. **Execution Driver (`run_simulation!`):** Advances the simulation to target time $T$, manages step callbacks (console logging, VTK snapshots), instruments sub-stages with `TimerOutputs`, and prints formatted timing tables:

```julia
using VlasovDG
using TimerOutputs

# 1. Problem & Solver Configuration
sim = setup_alfven_wave(
    Nx = 32,
    Nv = (8, 8, 8),
    stepper = :lowstorage_rk2,
    cfl = 0.3
)

# 2. Execution with fine-grained profiling
sol = run_simulation!(sim;
    tspan = (0.0, 1.0),
    callbacks = [VTKCallback(interval = 0.2, outdir = "vtk_alfven")],
    show_timer = true
)
```

#### Hierarchical Timing Sections
Using `@timeit sim.timer "Section"` inside `step!` and `run_simulation!`:
- `"Vlasov DG RHS"`: Spatial and velocity DG derivative contractions and numerical fluxes.
- `"Positivity Limiter"`: Zhang–Shu cell-average and nodal scaling.
- `"Moment Reductions"`: Phase-space reduction for $(n, \mathbf{u}, \mathbb{P})$.
- `"Field Solver (Ohm's Law)"`: Hyperbolic SAT jumps and electric field evaluation.
- `"Faraday Subcycling"`: High-frequency whistler subcycle loop.
- `"Boundary Conditions"`: Outer SAT boundary penalties and ghost cells.
- `"Obstacle Masking"`: Dielectric/conducting core and particle absorption.
- `"IO & Callbacks"`: VTK writing, checkpointing, and step logging.

At the conclusion of `run_simulation!`, `print_timer(sim.timer)` prints a standard formatted table:
```text
 ──────────────────────────────────────────────────────────────────
                                  Time                    Allocations      
                         ───────────────────────   ────────────────────────
    Tot / % measured:         1.24s / 98.4%             12.4MiB / 99.1%    

 Section                 ncalls     time    %tot     alloc    %tot
 ──────────────────────────────────────────────────────────────────
 Vlasov DG RHS              200    850ms   68.5%   4.10MiB   33.1%
 Faraday Subcycling        1000    180ms   14.5%   2.50MiB   20.2%
 Moment Reductions          200    110ms    8.9%   1.80MiB   14.5%
 Field Solver               200     50ms    4.0%   1.20MiB    9.7%
 Positivity Limiter         200     30ms    2.4%   1.10MiB    8.9%
 Boundary Conditions        200     15ms    1.2%    650KiB    5.2%
 ──────────────────────────────────────────────────────────────────
```

### 3.2 Target Demonstrations & Physical Observables

1. **Demonstration 1: Velocity-Space Gyration & Distribution Rotation (1D3V / 0D3V):**
   - **Physics:** An off-center Maxwellian beam in $(v_x, v_y)$ gyrates under a uniform perpendicular magnetic field $\mathbf{B} = B_0 \hat{\mathbf{z}}$.
   - **Observable:** The distribution function executes exact circular rotation in velocity space at gyrofrequency $\Omega_{ci}$.
   - **Verification:** Phase-space trajectory tracing, amplitude retention ($>95\%$), and kinetic energy conservation.
   - **Visualization:** Multi-panel plot showing $f(v_x, v_y)$ at $t = 0$, $t = \frac{1}{4} \tau_{ci}$, $t = \frac{1}{2} \tau_{ci}$, and $t = \tau_{ci}$, with circular trajectory overlay.

2. **Demonstration 2: Circularly Polarized Alfvén Wave Propagation (1D3V):**
   - **Physics:** Finite-amplitude transverse Alfvén wave propagating along a background magnetic field $\mathbf{B}_0 = B_0 \hat{\mathbf{x}}$.
   - **Observable:** Helical magnetic field $(B_y, B_z)$ and velocity $(u_y, u_z)$ perturbations propagating at Alfvén speed $v_A$ with constant magnitude $\|\mathbf{B}\| \equiv B_0$.
   - **Verification:** Phase speed matching $v_A$ and exact preservation of wave profile over multiple periods without dissipation.
   - **Visualization:** 1D transverse profiles $B_y(x)$ and $B_z(x)$, plus a 3D parametric hodogram $(x, B_y, B_z)$ displaying the uncorrupted helical wave structure.

3. **Demonstration 3: 1D Collisionless Hybrid Shock Tube / Discontinuity (1D3V):**
   - **Physics:** High-density, high-magnetic-field plasma expanding into a low-density downstream region (Brio-Wu / Riemann problem).
   - **Observable:** Formation of a fast shock, contact discontinuity, and rarefaction wave.
   - **Verification:** Rankine-Hugoniot jump relations for density $n/n_0$ and transverse magnetic field $B_y/B_0$.
   - **Visualization:** 1D multi-variable profile comparing density $n(x)$, magnetic pressure $B^2/2$, ion bulk velocity $u_x(x)$, and ion phase space $(x, v_x)$ showing downstream heating.

4. **Demonstration 4: 2D Supersonic Plasma Flow Past a Cylindrical Obstacle (2D3V):**
   - **Physics:** Super-Alfvénic solar wind ($M_A = 2.5$) flowing along $+x$ impacting an immersed absorbing cylindrical body with dielectric core.
   - **Observable:** Rapid formation of a curved 2D bow shock, dayside magnetic field pileup, and a downstream plasma shadow wake cavity.
   - **Verification:** Clear shock standoff distance $\Delta_{\text{standoff}}$ and wake density depletion $n \to 0$ stabilized by the regularized Hall term.
   - **Visualization:** 2D density heatmap $n(x, y)$ overlaid with magnetic field streamlines, and 1D cutline across the central Sun-obstacle-wake axis.

### 3.2 Automated Demo Runner & Plotting Implementation
- Update `docs/plotting.jl` to render these four pristine demonstrations.
- Update `docs/generate_figures.jl` to execute these four focused problems, generating:
  - `fig_demo_velocity_rotation.png`
  - `fig_demo_alfven_wave.png`
  - `fig_demo_shock_tube.png`
  - `fig_demo_obstacle_2d.png`
- Ensure total execution time for all four demos is $< 30\text{ seconds}$ on standard CPU hardware.

---

## 4. Milestone 22: Interactive Documentation Restructuring & Step-by-Step Runnable Tutorials

Milestone 22 reorganizes the documentation into an intuitive, accessible structure where users can read theory, copy runnable code, and inspect the resulting figures directly.

### 4.1 Documentation Structural Reorganization

```mermaid
graph TD
    Home["Home (index.md)"]
    GettingStarted["Getting Started (getting_started.md)"]
    Math["Mathematical Formulation (mathematical_formulation.md)"]
    
    subgraph Tutorials ["Demos & Tutorials (New Section)"]
        T1["Velocity Space Gyration (demos/velocity_rotation.md)"]
        T2["Alfven Wave Propagation (demos/alfven_wave.md)"]
        T3["Hybrid Shock Tube (demos/shock_tube.md)"]
        T4["2D Flow Past Obstacle (demos/flow_past_obstacle_2d.md)"]
    end
    
    subgraph Physics ["Physical Validations & Science"]
        V1["Physical Validations (physical_validations.md)"]
        V2["3D Space Physics & Obstacles (space_physics_obstacles.md)"]
    end

    subgraph Engineering ["HPC & Performance"]
        P1["Performance Benchmarks (performance.md)"]
        P2["Spatial AMR & Scaling (spatial_amr_scaling.md)"]
        P3["CFL Alleviation & Steppers (cfl_alleviation.md)"]
    end
    
    Vis["Visualization & I/O (visualization.md)"]
    API["API Reference (api.md)"]

    Home --> GettingStarted
    GettingStarted --> Tutorials
    Tutorials --> Physics
    Physics --> Engineering
    Engineering --> Vis
    Vis --> API
```

### 4.2 Restructuring Specific Pages
1. **Rename `docs/src/benchmarks.md` $\to$ `docs/src/physical_validations.md`:**
   - Focus exclusively on physics verification:
     - GEM Magnetic Reconnection Challenge (Harris sheet, Hall quadrupole $B_z$, reconnection rate).
     - Collisionless Bow Shock Rippling (transverse ion-ion instabilities).
     - Kinetic Dispersion Parity with PlasmaBO.jl.
   - Remove performance speedup tables from this page (moved to `performance.md`).

2. **Create New `docs/src/demos/` Directory:**
   - `demos/velocity_rotation.md`: Complete explanation, code snippet, and `fig_demo_velocity_rotation.png`.
   - `demos/alfven_wave.md`: Complete explanation, code snippet, and `fig_demo_alfven_wave.png`.
   - `demos/shock_tube.md`: Complete explanation, code snippet, and `fig_demo_shock_tube.png`.
   - `demos/flow_past_obstacle_2d.md`: Complete explanation, code snippet, and `fig_demo_obstacle_2d.png`.

3. **Restructure `docs/src/visualization.md`:**
   - Remove the awkward `### Automated In-Documentation Benchmark Pipeline` section.
   - Focus cleanly on:
     - Checkpoint/Restart pipeline (`save_checkpoint`, `load_checkpoint`).
     - ParaView export workflow (`write_vtk_fields`, `write_vtk_vdf`).
     - Pure-Julia `ReadVTK.jl` + `CairoMakie.jl` programmatic visualization examples.

4. **Update `docs/make.jl` & VitePress Config:**
   - Update navigation sidebar with hierarchical sections:
     - *Guide:* Home, Getting Started, Mathematical Formulation.
     - *Demos & Tutorials:* Velocity Rotation, Alfvén Wave, Shock Tube, 2D Flow Past Obstacle.
     - *Physics & Validation:* Physical Validations, 3D Space Physics & Obstacles.
     - *HPC & Architecture:* Performance Benchmarks, Spatial AMR & Scaling, CFL Alleviation.
     - *Tools:* Visualization & I/O, API Reference.

---

## 5. Phase 7 Milestone Roadmap

| Milestone | Key Deliverables | Primary Verification Target | Success Criteria | Status |
|---|---|---|---|---|
| **Milestone 20**<br/>*Standardized Performance Benchmarking & CI* | 1. Standard `SUITE = BenchmarkGroup()` in `benchmark/benchmarks.jl`<br/>2. Parametric benchmarks: 1D3V/2D3V RHS, moments, field solver, sparse pool<br/>3. GitHub Actions CI workflow with `AirspeedVelocity.jl`<br/>4. Dedicated performance documentation page `docs/src/performance.md` | - `SUITE` runs cleanly with `@benchmark`<br/>- CI automated benchmark comparison workflow<br/>- Accurate MDOF/s throughput and memory metrics | Automated CI performance tracking | **Completed** |
| **Milestone 21**<br/>*Trixi-Style Architecture, TimerOutputs & 1D/2D Demos* | 1. Trixi-style separation of problem setup, solver configuration, and `run_simulation!` driver<br/>2. `TimerOutputs.jl` instrumentation of all DG, moment, field, limiter, and subcycle stages<br/>3. 1D3V Velocity-space gyration rotation demo<br/>4. 1D3V Circularly polarized Alfvén wave propagation demo<br/>5. 1D3V Hybrid shock tube / collisionless shock demo<br/>6. 2D3V Supersonic flow past cylindrical obstacle demo<br/>7. Unambiguous, high-DPI `CairoMakie` scientific figures | - Execution time $< 10\text{s}$ per demo on CPU<br/>- `TimerOutputs` formatted table printed automatically<br/>- Unmistakable physical features (no transients/oscillations)<br/>- Clear analytical agreement (orbit, wave speed, jumps) | Modular Trixi-style driver & pristine physical figures | **Completed** |
| **Milestone 22**<br/>*Documentation Restructuring & Step-by-Step Tutorials* | 1. Rename `benchmarks.md` $\to$ `physical_validations.md`<br/>2. Create `docs/src/demos/` with 4 step-by-step runnable tutorials<br/>3. Clean up `docs/src/visualization.md`<br/>4. Update `docs/make.jl` and VitePress sidebar hierarchy<br/>5. Full documentation build verification | - 0 Documenter warnings or broken links<br/>- Users can copy-paste code and reproduce exact plots<br/>- Clean separation of physical validation and performance | Modern, intuitive documentation site | **Completed** |

---

## 6. Implementation Sequence & Quality Gates

```mermaid
graph TD
    S1["Step 1 (Milestone 20):<br/>Refactor benchmark/benchmarks.jl with BenchmarkTools SUITE<br/>Create .github/workflows/benchmarks.yml with AirspeedVelocity.jl"]
    S2["Step 2 (Milestone 20):<br/>Create docs/src/performance.md documenting throughput & scaling"]
    S3["Step 3 (Milestone 21):<br/>Add TimerOutputs.jl & implement Trixi-style problem setup + run_simulation!"]
    S4["Step 4 (Milestone 21):<br/>Implement fast, pristine 1D & 2D physics demonstration scripts"]
    S5["Step 5 (Milestone 21):<br/>Render high-fidelity demonstration figures with CairoMakie"]
    S6["Step 6 (Milestone 22):<br/>Rename benchmarks.md -> physical_validations.md<br/>Create docs/src/demos/ step-by-step runnable tutorial pages"]
    S7["Step 7 (Milestone 22):<br/>Clean up visualization.md & update docs/make.jl sidebar navigation"]
    S8["Step 8 (Verification):<br/>Run full test suite (Pkg.test()), execute docs/make.jl, verify 0 warnings"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
```

1. **Step 1 (Milestone 20 - Performance Benchmarking):**
   - Refactor `benchmark/benchmarks.jl` into a standard `BenchmarkTools.BenchmarkGroup` hierarchy (`SUITE`).
   - Add `.github/workflows/benchmarks.yml` configuring `AirspeedVelocity.jl` to run and compare benchmarks on pull requests and commits to `main`.
2. **Step 2 (Milestone 20 - Performance Documentation):**
   - Author `docs/src/performance.md` covering throughput (MDOF/s), memory scaling (SSP-RK3 vs Low-Storage RK2), and multi-threading/GPU acceleration.
3. **Step 3 (Milestone 21 - Simulation Architecture & TimerOutputs.jl):**
   - Add `TimerOutputs.jl` to `Project.toml` `[deps]`.
   - Instrument `Simulation` and `step!` with `@timeit` for all solver phases (`vlasov_rhs`, `limiter`, `moments`, `field_solver`, `subcycling`, `boundaries`, `io`).
   - Implement `run_simulation!(sim; tspan, dt, callbacks, show_timer = true)` adhering to Trixi's modular design.
4. **Step 4 (Milestone 21 - Pristine 1D/2D Demos):**
   - Implement four calibrated, physical demonstration runners adhering to the setup $\to$ run pattern:
     - `setup_velocity_rotation`: Ion gyration in $(v_x, v_y)$ with circular orbit overlay.
     - `setup_alfven_wave`: Nonlinear circularly polarized Alfvén wave propagating across periodic boundaries.
     - `setup_shock_tube`: 1D hybrid shock tube with steep density jump, magnetic jump, and phase space heating.
     - `setup_obstacle_2d`: 2D supersonic flow past an obstacle showing clean bow shock standoff and wake cavity.
5. **Step 5 (Milestone 21 - Figure Generation):**
   - Update `docs/plotting.jl` and `docs/generate_figures.jl` to generate and save the high-resolution figures into `docs/src/assets/figures/`.
   - Verify visually that each figure displays unmistakable, physically meaningful plasma physics phenomena without grid noise or unformed transients.
6. **Step 6 (Milestone 22 - Tutorials & Reorganization):**
   - Move `docs/src/benchmarks.md` to `docs/src/physical_validations.md`.
   - Create `docs/src/demos/velocity_rotation.md`, `docs/src/demos/alfven_wave.md`, `docs/src/demos/shock_tube.md`, and `docs/src/demos/flow_past_obstacle_2d.md`.
   - Embed the runnable code blocks and corresponding generated figures side-by-side.
7. **Step 7 (Milestone 22 - Visualization Cleanup & Sidebar):**
   - Clean up `docs/src/visualization.md`, removing the awkward pipeline note and focusing on clean API usage.
   - Update `docs/make.jl` with the new hierarchical sidebar structure.
8. **Step 8 (Quality Assurance & CI Gate):**
   - Run `julia --project=. -e "using Pkg; Pkg.test()"` to ensure 100% passing tests (including Aqua QA).
   - Run `julia --project=docs docs/make.jl` to confirm the entire VitePress site builds cleanly with zero warnings or broken references.
