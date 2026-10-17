# VlasovDG.jl: Phase 5 Architecture & Implementation Plan

**Scope:** Full 3D3V Phase-Space Architecture, Field Splitting ($\mathbf{B}_0 + \mathbf{B}_1$), Complex Boundary System, In-Documentation Automated Visualizations (`ReadVTK.jl` + `CairoMakie.jl`), Live Demonstration Pipelines, and GitHub Actions CI Validations  
**Timeline:** Milestones 14–19  
**Status:** Active Design & Implementation Plan (Milestones 14–16 Complete; Milestones 17–19 Planned)  
**Location:** [plans/PHASE5_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE5_PLAN.md)  
**Related Documents:** [plans/PHASE1_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE1_PLAN.md) | [plans/PHASE2_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE2_PLAN.md) | [plans/PHASE3_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE3_PLAN.md) | [plans/PHASE4_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE4_PLAN.md) | [plans/PROGRESS_SUMMARY.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PROGRESS_SUMMARY.md)

---

## 1. Executive Vision for Phase 5

Phase 5 addresses two transformative pillars of `VlasovDG.jl`:

1. **Part I: Full 3D3V Phase-Space Physics & Boundary Systems (Milestones 14–16 — COMPLETED):**
   - **Intrinsic Magnetic Field Splitting ($\mathbf{B} = \mathbf{B}_0 + \mathbf{B}_1$):** Separates static planetary dipole/background fields from dynamic plasma perturbations, analytically preserving $\nabla \cdot \mathbf{B}_0 = 0$ and $\nabla \times \mathbf{B}_0 = 0$ to $< 10^{-14}$.
   - **Outer & Inner Boundary Conditions:** Inflow/outflow characteristics and immersed spherical obstacles with particle absorption/reflection and dielectric/superconducting electrodynamics.
   - **Full 3D3V Phase-Space DG Engine (6D):** 12-face upwind DG-GLL advection kernels, 3D SBP-SAT Dedner GLM field solver, 3D moment reductions, 3D Zhang-Shu limiter, and 3D Boris rotation.
   - **3D Global Science Benchmarks:** Mini-magnetosphere dipole standoff and lunar wake cavity formation.

2. **Part II: In-Documentation Automated Visualizations, Demonstration Generation & Test Validations (Milestones 17–19 — PLANNED):**
   - **End-to-End Scientific Visualization Pipeline:** Eliminates manual ParaView post-processing by integrating [`ReadVTK.jl`](https://github.com/JuliaVTK/ReadVTK.jl) for programmatic ingestion of `.vtr` rectilinear meshes and [`CairoMakie.jl`](https://github.com/MakieOrg/Makie.jl) for publication-quality multi-panel vector rendering.
   - **Live In-Docs Example Execution:** Leverages the lightweight benchmarks in `examples/` (`bow_shock.jl`, `gem_reconnection.jl`, `mini_magnetosphere_3d.jl`, `lunar_wake_3d.jl`) to generate high-resolution figures directly during documentation builds.
   - **Automated GitHub Actions CI Validation:** Executes the demonstration and visualization suite in continuous integration, verifying visual outputs, testing against numerical regressions, and deploying up-to-date figures on every release and commit to `main`.

```mermaid
mindmap
  root((Phase 5 Architecture))
    Part I: 3D3V Core Physics (Complete)
      Milestone 14: Field Splitting & Obstacles
        B0(x) + B1(x, t) Splitting
        SphericalObstacle (Absorb / Reflect)
        DomainBoundaries3D (Inflow / Outflow)
      Milestone 15: Full 3D3V Phase-Space Engine
        6D PhaseSpacePool & Grid
        12-Face Upwind Vlasov Kernels
        3D SBP-SAT Dedner GLM
        3D Moments, Limiter & Boris
      Milestone 16: Space Physics Benchmarks
        3D Mini-Magnetosphere Standoff
        3D Lunar Wake Cavity
        Regularized Hall Electrodynamics
    Part II: Automated Visualizations & CI (Planned)
      Milestone 17: ReadVTK + CairoMakie
        ReadVTK.jl Rectilinear Data Ingestion
        Point & Cell Data Extraction
        CairoMakie Scientific Themes & Colormaps
        Multi-D Streamlines & Velocity Slices
      Milestone 18: Live Documentation Demonstrations
        Automated docs/generate_figures.jl Runner
        Bow Shock Rippling & Crescent VDFs
        GEM Reconnection Quadrupole Hall Bz
        3D Standoff & Lunar Wake Figures
        Dynamic Embed in VitePress Manual
      Milestone 19: Test Validations & CI Workflow
        ReadVTK Round-Trip Validation Tests
        CairoMakie Headless Render Tests
        GitHub Actions CI Pipeline (.github/workflows/docs.yml)
        Ephemeral Cleanup & Zero-Leak Guarantee
```

---

## 2. Milestone 14: Magnetic Field Splitting & Outer/Inner Obstacle Boundary Conditions (COMPLETE)

*Delivered in commit `0861724`.*
- Implemented `FieldSplitting.jl`: `AbstractBackgroundField`, `UniformBackgroundField`, and `DipoleField` with regularized core radius.
- Generalized Ohm's law and Faraday-GLM rewritten to evolve strictly perturbation field $\mathbf{B}_1$ and curl current $\mathbf{J}_1 = \nabla \times \mathbf{B}_1$.
- Implemented `Boundaries.jl`: `DomainBoundaries1D`, `DomainBoundaries2D`, and `DomainBoundaries3D` supporting directional `InflowBoundary`, `OutflowBoundary`, `ConductingWallBoundary`, and `PeriodicBoundary`.
- Implemented `Obstacles.jl`: `SphericalObstacle` with particle absorption/reflection and dielectric/superconducting core electrodynamics.

---

## 3. Milestone 15: Full 3D3V Phase-Space Architecture & 6D Kinetic Solvers (COMPLETE)

*Delivered in commit `4ae7807`.*
- Implemented `Grids3D.jl`: `PhaseGrid3D3V`, `HybridFields3D`, and `PhaseSpacePool3D3V` with 12-face neighbor connectivity table.
- Implemented `KernelsVlasov3D.jl`: 12-face upwind 6D DG-GLL advection kernels with fused stage update registers.
- Implemented `FieldSolver3D.jl`: 3D SBP-SAT spatial differentiation, curl, and Dedner hyperbolic divergence cleaning (GLM).
- Implemented `KernelsMoments3D.jl`: parallel moment reductions over $4^3 = 64$ velocity nodes.
- Implemented `KernelsLimiter.jl` (`zhang_shu_limiter_3d!`) and `CFLAlleviation.jl` (`boris_rotation_step_3d!`).
- Extended `IO.jl`: 3D rectilinear `.vtr` and 3D volumetric VDF exporters.

---

## 4. Milestone 16: Integrated 3D3V Global Mini-Magnetosphere & Obstacle Science Benchmark (COMPLETE)

*Delivered in commit `c8af839`.*
- Integrated `ssp_rk3_hybrid_step_3d!` and `ssp_rk2_lowstorage_hybrid_step_3d!` into `TimeIntegration.jl` and `Simulation.jl`.
- Formulated smooth regularized Hall weighting $w_{\text{hall}} = n / (n^2 + n_{\text{cutoff}}^2)$, preventing $1/n$ division singularities in obstacle cores and deep wake cavities.
- Developed `examples/mini_magnetosphere_3d.jl` (supersonic solar wind past planetary dipole) and `examples/lunar_wake_3d.jl` (unmagnetized wake cavity).
- Verified in `test/test_mini_magnetosphere.jl` (15/15 tests green).
- Created `docs/src/space_physics_obstacles.md` and verified documentation build with DocumenterVitepress.

---

## 5. Milestone 17: ReadVTK.jl Ingestion & CairoMakie.jl Scientific Visualization Architecture

Milestone 17 builds a pure-Julia, programmatic data extraction and visualization engine that bridges simulation VTK outputs with modern scientific plotting.

### 5.1 Programmatic VTK Data Ingestion with `ReadVTK.jl`
While ParaView is ideal for interactive exploration, automated documentation and CI require headless, scriptable data loading. We integrate `ReadVTK.jl` to parse `.vtr` files generated by `WriteVTK.jl`:

```julia
using ReadVTK

# 1. Open rectilinear grid file
vtk = VTKFile("shock_output/shock_fields_00020.vtr")

# 2. Extract spatial coordinate axes (x, y, z)
coords = get_coordinates(vtk)
x_coords = coords[1]
y_coords = coords[2]

# 3. Extract point data scalars and vectors
point_data = get_point_data(vtk)
n_data = get_data(point_data["n"])           # Array{Float64, 2}
Bx_data = get_data(point_data["Bx"])
By_data = get_data(point_data["By"])
Bz_data = get_data(point_data["Bz"])
```

### 5.2 Publication-Quality CairoMakie Scientific Design System
We define publication-ready theme presets tailored for space plasma physics:
* **Typography & Layout:** Clean sans-serif fonts, explicit tick formatting, unified colorbars with physical units ($\Omega_{ci}$, $d_i$, $v_A$, $B_0, n_0$).
* **Colormap Selection:**
  - **Sequential (`:inferno`, `:viridis`):** Plasma density $n$, magnetic field strength $\|\mathbf{B}\|$, temperature $T$.
  - **Diverging (`:balance`, `:coolwarm`, `:vik`):** Quadrupole Hall magnetic field $B_z$, reconnection electric field $E_z$, parallel current density $J_z$.
  - **Logarithmic (`:plasma`):** Velocity distribution functions $f(v_x, v_y, v_z)$ spanning multiple orders of magnitude.

### 5.3 Core Multi-Dimensional Plotting Primitives
We construct specialized plotting routines in `src/Visualization.jl` (or a documentation helper module):
1. **2D Field Heatmap with Streamlines:**
   - Overlays magnetic field line streamlines (`streamplot`) on top of plasma density $n(x, y)$ or Hall $B_z(x, y)$.
2. **1D Cutline Comparison:**
   - Extracts 1D transverse or normal slices across shocks or current sheets, comparing against theoretical jump conditions.
3. **2D & 3D Velocity Distribution Slices:**
   - Projections of 3D VDF cubes: $(v_x, v_y)$, $(v_x, v_z)$, and $(v_y, v_z)$ contour cuts highlighting gyrophase-bunched crescent distributions.
4. **3D Isosurface & Multi-Slice Views:**
   - Orthogonal configuration slices $(x-y, x-z, y-z)$ displaying 3D bow shocks, magnetopause standoff, and lunar wake cavities.

---

## 6. Milestone 18: In-Documentation Live Demonstration Generation & Figure Pipelines

Milestone 18 couples the cheap benchmark examples in `examples/` with the documentation build, generating publication figures dynamically on every CI run.

### 6.1 Demonstration Pipeline Architecture

```mermaid
sequenceDiagram
    participant CI as GitHub Actions / docs/make.jl
    participant Gen as docs/generate_figures.jl
    participant Ex as examples/ (*.jl)
    participant VTK as WriteVTK & ReadVTK
    participant Makie as CairoMakie.jl
    participant Vite as DocumenterVitepress

    CI->>Gen: Execute Figure Generation
    Gen->>Ex: Run lightweight simulation (10-20 steps)
    Ex->>VTK: Write temporary .vtr files
    Gen->>VTK: ReadVTK.jl parses coordinates & fields
    Gen->>Makie: Render multi-panel figures (.png)
    Makie->>Gen: Save to docs/src/assets/figures/
    Gen->>VTK: Cleanup temporary .vtr files
    CI->>Vite: Build MarkdownVitepress site with live figures
```

### 6.2 Target Benchmark Figures Generated Live

1. **Figure 1: 2D Collisionless Bow Shock Rippling (`examples/bow_shock.jl`):**
   - **Panel A:** 2D density heatmap $n(x, y)$ displaying the supersonic shock front and ion-ion cross-field transverse ripples.
   - **Panel B:** Transverse cutline profile $n(x, y_{\text{mid}})$ showing Rankine-Hugoniot density and magnetic jump $B/B_0$.
   - **Panel C:** Upstream vs downstream velocity distribution function $f(v_x, v_y)$ revealing specularly reflected ion crescents.
2. **Figure 2: GEM Magnetic Reconnection (`examples/gem_reconnection.jl`):**
   - **Panel A:** Reconnection flux topology with magnetic field streamlines over current sheet thinning $J_z(x, y)$.
   - **Panel B:** Hall quadrupole magnetic field $B_z(x, y)$ in the ion diffusion region.
   - **Panel C:** Non-gyrotropic crescent ion VDF at the central magnetic X-line $(v_x, v_z)$.
3. **Figure 3: 3D Global Mini-Magnetosphere (`examples/mini_magnetosphere_3d.jl`):**
   - **Panel A:** Equatorial cut ($z=0$) showing solar wind compression of the planetary dipole field and dayside magnetopause standoff.
   - **Panel B:** Polar cusp cut ($y=0$) showing high-latitude magnetic funnels and obstacle shielding.
4. **Figure 4: 3D Lunar Wake Cavity (`examples/lunar_wake_3d.jl`):**
   - **Panel A:** Downstream plasma shadow cavity with deep density depletion ($n \ll 0.05$).
   - **Panel B:** Ambipolar electric field potential profile across the lunar terminator into the vacuum core.

### 6.3 VitePress Documentation Integration
- Update [docs/src/benchmarks.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/docs/src/benchmarks.md) with Figures 1 & 2.
- Update [docs/src/space_physics_obstacles.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/docs/src/space_physics_obstacles.md) with Figures 3 & 4.
- Update [docs/src/visualization.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/docs/src/visualization.md) with interactive code tutorials for `ReadVTK.jl` + `CairoMakie.jl`.

---

## 7. Milestone 19: Visualization Test Validations & Automated GitHub Actions CI Workflow

Milestone 19 ensures that the visualization and demonstration pipeline is robustly tested and automatically executed in GitHub Actions CI.

### 7.1 Unit & Visual Validation Test Suite (`test/test_visualization.jl`)
* **ReadVTK Ingestion Verification:**
  - Verify that `ReadVTK.jl` successfully reads 2D and 3D `.vtr` files generated by `write_vtk_fields` and `write_vtk_vdf`.
  - Check that extracted array shapes match grid dimensions (`Nx`, `Ny`, `Nz`, `Nvx`, `Nvy`, `Nvz`).
  - Verify numerical identity ($< 10^{-14}$) between in-memory `sim.fields` and VTK-parsed arrays.
* **CairoMakie Headless Render Verification:**
  - Verify that all figure generation functions execute cleanly without thrown exceptions.
  - Check that output `.png` files exist, have non-zero file sizes, and valid image headers.
  - Verify that rendered data contains no `NaN` or `Inf` values.
* **Aqua QA Compatibility:**
  - Ensure any new helper modules or exports pass Aqua quality assurance with 0 unbound type parameters or method ambiguities.

### 7.2 GitHub Actions CI Pipeline Configuration (`.github/workflows/docs.yml`)
* **Environment Provisioning:**
  - Add `ReadVTK` and `CairoMakie` to `docs/Project.toml`.
  - Ensure headless rendering on Linux runners without X11 server errors (CairoMakie uses pure CPU software rendering, avoiding OpenGL/GPU dependencies).
* **Automated Figure Build Step:**
  - Automatically invoke `julia --project=docs docs/generate_figures.jl` prior to `makedocs(...)`.
  - Cache figure assets where appropriate to optimize CI build times (<2 minutes total).
* **Ephemeral Workspace Hygiene:**
  - Ensure intermediate `.vtr` simulation files are deleted after figure rendering, keeping the repository and gh-pages deployment clean.

---

## 8. Phase 5 Milestone Roadmap

| Milestone | Key Deliverables | Primary Verification Target | Success Criteria | Status |
|---|---|---|---|---|
| **Milestone 14**<br/>*Field Splitting & Boundaries* | 1. $\mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$ splitting<br/>2. Analytic Dipole & Uniform background fields<br/>3. Directional Inflow/Outflow/Wall/Periodic BCs<br/>4. Immersed Spherical Obstacle body ($R_B$)<br/>5. Superconducting vs Dielectric core electrodynamics | - Dipole field preserved to $< 10^{-14}$<br/>- Div B clean without dipole dissipation<br/>- Lunar wake cavity formation ($n < 0.05$)<br/>- Exact particle flux conservation at walls | Zero divergence error on $\mathbf{B}_0$<br/>Zero allocation in BC evaluation | **Complete** |
| **Milestone 15**<br/>*Full 3D3V Phase-Space DG Engine* | 1. `PhaseGrid3D3V`, `HybridFields3D`, `PhaseSpacePool3D3V`<br/>2. 3D SBP-SAT derivatives & Dedner GLM cleaning<br/>3. 12-face upwind 6D Vlasov DG kernels<br/>4. 3D3V moment reductions ($n, \mathbf{u}, \mathbb{P}$)<br/>5. 3D3V Zhang-Shu limiter & 3D3V Boris splitting<br/>6. 3D rectilinear `.vtr` ParaView exporter | - 3D oblique Alfvén wave dispersion ($< 1\%$ error)<br/>- 3D solid-body gyration amplitude $> 95\%$<br/>- Strict mass conservation $< 10^{-14}$<br/>- Positivity $f \ge 0$ in 3D shock | Full 6D GPU execution<br/>Zero allocations in time step | **Complete** |
| **Milestone 16**<br/>*3D Mini-Magnetosphere Benchmark* | 1. Coupled 3D3V simulation driver with $\mathbf{B}_0$ and obstacle<br/>2. Regularized Hall weighting $w_{\text{hall}}$ in deep cavities<br/>3. 3D Mini-Magnetosphere standoff benchmark<br/>4. 3D Lunar wake cavity benchmark<br/>5. DocumenterVitepress 3D Space Physics manual | - Bow shock jump relations match Rankine-Hugoniot<br/>- $R_{\text{mp}}$ scales with $(M^2 / \rho u^2)^{1/6}$<br/>- Energy conservation $< 0.1\%$ drift<br/>- Non-thermal ion crescent VDFs in cusps | Benchmark report & ParaView 3D visualizations | **Complete** |
| **Milestone 17**<br/>*ReadVTK & CairoMakie Visualization* | 1. `ReadVTK.jl` ingestion for 2D/3D `.vtr` fields and VDFs<br/>2. Publication-quality CairoMakie theme & colormap presets<br/>3. 2D Field heatmaps with magnetic streamlines<br/>4. 1D Cutline profiles (shock jump & current sheet)<br/>5. 2D/3D Velocity distribution slices and projections | - Precise coordinate & field extraction matching simulation<br/>- Vector & scalar point data consistency<br/>- Diverging colormaps for Hall $B_z$ / reconnection $E_z$<br/>- Multi-panel figure generation without memory leaks | Scriptable pure-Julia plotting pipeline | **Planned** |
| **Milestone 18**<br/>*In-Docs Demonstration Generation* | 1. Automated runner `docs/generate_figures.jl`<br/>2. Live execution of `bow_shock.jl` & `gem_reconnection.jl`<br/>3. Live execution of `mini_magnetosphere_3d.jl` & `lunar_wake_3d.jl`<br/>4. High-resolution multi-panel PNG figure generation<br/>5. Embedding dynamic figures in VitePress documentation | - Execution of all 4 examples in $< 60\text{ seconds}$<br/>- Publication figures generated for all benchmarks<br/>- Seamless integration into `benchmarks.md` and `space_physics_obstacles.md` | Zero broken images in docs<br/>0 Documenter warnings | **Planned** |
| **Milestone 19**<br/>*CI Test Validations & Automation* | 1. Unit test suite in `test/test_visualization.jl`<br/>2. `ReadVTK` round-trip numerical identity tests<br/>3. CairoMakie headless rendering verification<br/>4. GitHub Actions CI integration in `.github/workflows/docs.yml`<br/>5. Ephemeral artifact cleanup & zero-leak guarantee | - 100% test pass on visualization testset<br/>- Automated docs deployment with fresh figures on CI<br/>- Zero untracked `.vtr` files left in repo | Continuous live documentation deployment | **Planned** |

---

## 9. Implementation Sequence for Milestones 17–19

```mermaid
graph TD
    S1["Step 1 (Milestone 17):<br/>Add ReadVTK & CairoMakie to docs/Project.toml<br/>Implement VTK ingestion & plotting helpers"]
    S2["Step 2 (Milestone 17):<br/>Create multi-panel plotting recipes for 2D/3D fields & VDFs"]
    S3["Step 3 (Milestone 18):<br/>Create docs/generate_figures.jl running lightweight benchmarks"]
    S4["Step 4 (Milestone 18):<br/>Embed generated figures in benchmarks.md & space_physics_obstacles.md"]
    S5["Step 5 (Milestone 19):<br/>Implement test/test_visualization.jl for ReadVTK & CairoMakie"]
    S6["Step 6 (Milestone 19):<br/>Update .github/workflows/docs.yml and verify full CI workflow"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

1. **Step 1 (Milestone 17 - Foundation):**
   - Add `ReadVTK` and `CairoMakie` to `docs/Project.toml`.
   - Build a visualization utility script/module that loads `.vtr` files, unpacks mesh coordinates, points, and velocity slices, and formats them for plotting.
2. **Step 2 (Milestone 17 - Plotting Recipes):**
   - Implement plotting functions for:
     - 2D Bow Shock with density heatmaps, magnetic streamlines, and crescent VDFs.
     - 2D GEM Reconnection with Hall quadrupole $B_z$, reconnection flux, and X-line crescent distributions.
     - 3D Mini-Magnetosphere equatorial and polar cuts showing dipole compression.
     - 3D Lunar Wake cavity profiles showing plasma density shadow and ambipolar potential.
3. **Step 3 (Milestone 18 - Figure Pipeline):**
   - Create `docs/generate_figures.jl` that executes the four lightweight benchmark scripts with calibrated parameters (<60s total execution).
   - Generate high-DPI vector/PNG figures into `docs/src/assets/figures/`.
   - Ensure intermediate `.vtr` files are cleaned up after extraction.
4. **Step 4 (Milestone 18 - Documentation Integration):**
   - Update `docs/src/benchmarks.md` and `docs/src/space_physics_obstacles.md` with the newly rendered figures.
   - Update `docs/src/visualization.md` detailing the `ReadVTK.jl` + `CairoMakie.jl` workflow.
   - Run `julia --project=docs docs/make.jl` to confirm 0 errors and 0 warnings.
5. **Step 5 (Milestone 19 - Test Validations):**
   - Create `test/test_visualization.jl` testing `ReadVTK` extraction, array accuracy, and `CairoMakie` rendering.
   - Include `test_visualization.jl` in `test/runtests.jl` and run `Pkg.test()`.
6. **Step 6 (Milestone 19 - CI Automation):**
   - Update `.github/workflows/docs.yml` to run `generate_figures.jl` as part of documentation deployment.
   - Verify git status is clean, commit all changes, and document the completion in `plans/PROGRESS_SUMMARY.md`.
