# VlasovDG.jl: Phase 9 Architecture & Implementation Plan

**Scope:** Production Usability, TTFX Optimization, and 2D Global Kinetic Magnetosphere:
1. **Precompilation Workflow:** Seamless Time-To-First-Execution (TTFX) optimization via `PrecompileTools.jl` for 1D, 2D, and 3D kinetic pipelines.
2. **2D Global Kinetic Magnetosphere:** Supersonic solar wind flow, in-plane planetary dipole field ($\mathbf{B}_0$), conducting inner body boundary, detached bow shock, and southward IMF reconnecting magnetopause.
3. **Adaptive Time Stepping (PID CFL Controller):** Dynamic step size regulation for shock steepening and bursty magnetic reconnection jets.
4. **Magnetospheric Diagnostics & Multi-Panel Visualization:** Standoff distance, Hall quadrupole signatures, and automated publication-grade plotting.
5. **In-Documentation Live Benchmarks & Test Suite:** Dedicated test suite and live generation in VitePress documentation.

**Timeline:** Milestones 29–33  
**Status:** In Inception / Planning  
**Location:** [plans/PHASE9_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE9_PLAN.md)  
**Related Documents:** [plans/PHASE5_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE5_PLAN.md) | [plans/PHASE6_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE6_PLAN.md) | [plans/PHASE7_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE7_PLAN.md) | [plans/PHASE8_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE8_PLAN.md) | [plans/PROGRESS_SUMMARY.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PROGRESS_SUMMARY.md)

---

## 1. Executive Vision & Problem Statement

### 1.1 Motivation
Through Phases 1–8, `VlasovDG.jl` has built an advanced continuum kinetic framework:
- Full 1D3V, 2D3V, and 3D3V phase-space Discontinuous Galerkin discretizations.
- Dynamic block-sparse velocity grids and 2:1 adaptive mesh refinement (AMR) with machine-precision mortar fluxes.
- Exact discrete invariant auditing (Hamiltonian energy, Poynting balance, Casimirs).
- Conservative Dougherty collision operators satisfying the $H$-theorem.
- High-order tensor-product spectral Poisson solvers.
- Curvilinear metric transformations satisfying the discrete Geometric Conservation Law (GCL $< 10^{-14}$).
- IMEX Additive Runge-Kutta steppers enabling super-CFL gyro-kinetic integration ($\Omega_{ci} \Delta t \ge 10\text{--}20$).

To bring `VlasovDG.jl` to premier usability for space physics researchers, two major operational goals must be achieved:
1. **Elimination of Just-In-Time (JIT) Compilation Latency (TTFX):**
   - In Julia, high-order Discontinuous Galerkin kernels parameterized over dimensions, floating-point types, and backends generate substantial LLVM compilation overhead upon first call (often 10–25 seconds).
   - By integrating `PrecompileTools.jl` into the package build workflow, standard execution paths (grid creation, moments, Vlasov DG RHS, positivity limiters, Faraday subcycling, Poisson, and IMEX stages) will be compiled into the system image during package installation, reducing time-to-first-step to $< 0.5\text{ seconds}$.
2. **Canonical 2D Kinetic Magnetosphere Benchmark:**
   - Planetary space physics requires simulating the self-consistent interaction between a supersonic magnetized solar wind and an intrinsic dipolar magnetic field.
   - While 3D magnetospheres are computationally demanding, a **2D3V in-plane dipole magnetosphere** captures all fundamental boundary layers:
     - The **detached bow shock** standing upstream where the supersonic solar wind is decelerated and heated.
     - The **magnetosheath** turbulent flow region.
     - The **day-side magnetopause** undergoing anti-parallel magnetic reconnection driven by a southward Interplanetary Magnetic Field (IMF).
     - The **conducting inner obstacle boundary** modeling the planetary ionosphere / core.
     - The **magnetic cusps** and **magnetotail current sheet**.
   - By making the planetary dipole moment adjustable, users can scale the maximum gyro-frequency $\Omega_{ci,\max}$ and standoff distance $R_{mp}$, achieving execution in seconds on laptop CPUs while scaling seamlessly to high-resolution research runs.

```mermaid
mindmap
  root((Phase 9 Architecture))
    Pillar 1: Precompilation Workflow (PrecompileTools.jl)
      1D, 2D, 3D Grid & Memory Pools
      Vlasov DG RHS & Stage Updates
      Moment Reductions & Ohm's Law
      Faraday Subcycling & Divergence Cleaning
      IMEX & Poisson Solvers
      TTFX Latency Reduction (< 0.5s)
    Pillar 2: 2D Global Kinetic Magnetosphere
      In-Plane Dipole Background Field (B0)
      Conducting Inner Body Obstacle (Superconducting E||=0)
      Supersonic / Super-Alfvénic Inflow (Bow Shock)
      Southward IMF (Reconnecting Magnetopause & Cusps)
      Tunable Dipole Strength for Fast CI / Deep Science
    Pillar 3: Adaptive Time Stepping (PID CFL Controller)
      Dynamic Acceleration & Shock Detection
      Wave Speed Monitoring (Fast Magnetosonic & Gyromotion)
      Embedded Error Regulation
    Pillar 4: Scientific Diagnostics & Visualization
      Standoff Distance & Shock Jump Calculator
      Reconnection Rate & Hall Quadrupole B_z Tracker
      Publication Multi-Panel CairoMakie Plotting
      VitePress In-Documentation Benchmark Pipeline
```

---

## 2. Milestone 29: Production Precompilation & TTFX Optimization via PrecompileTools.jl

### 2.1 Scope & Architecture
- Add `PrecompileTools = "1"` to `[deps]` and `[compat]` in [Project.toml](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/Project.toml).
- Construct a dedicated precompilation workload in `src/PrecompileWorkload.jl` and include it within `src/VlasovDG.jl`:
  ```julia
  using PrecompileTools: @setup_workload, @compile_workload

  @setup_workload begin
      # Minimal phase-space allocations
      backend = CPU()
      @compile_workload begin
          # 1. 1D3V execution path
          grid1, pool1, flds1, mgr1 = create_dense_grid_1d3v(backend; Nx=1, Nv=(1,1,1))
          basis1 = gll_basis4(Float64)
          vlasov_dg_rhs!(pool1, flds1, basis1, grid1, mgr1.n_active)
          compute_moments!(flds1, pool1, basis1, grid1, mgr1.n_active)
          zhang_shu_limiter!(pool1, basis1, mgr1.n_active)
          solve_fields_subcycled!(flds1, basis1, grid1.dx_inv, 0.01; n_sub=2)
          imex_ark2_vlasov_step_1d!(pool1, flds1, basis1, grid1, mgr1; dt=0.01)

          # 2. 2D3V execution path
          grid2, pool2, flds2, mgr2 = create_dense_grid_2d3v(backend; Nx=1, Ny=1, Nv=(1,1,1))
          vlasov_dg_rhs_2d!(pool2, flds2, basis1, grid2, mgr2.n_active)
          compute_moments_2d!(flds2, pool2, basis1, grid2, mgr2.n_active)
          zhang_shu_limiter_2d!(pool2, basis1, mgr2.n_active)
          solve_fields_subcycled_2d!(flds2, basis1, grid2, 0.01; n_sub=2)

          # 3. 3D3V execution path
          grid3, pool3, flds3, mgr3 = create_dense_grid_3d3v(backend; Nx=1, Ny=1, Nz=1, Nv=(1,1,1))
          compute_moments_3d!(flds3, pool3, basis1, grid3, mgr3.n_active)
          zhang_shu_limiter_3d!(pool3, basis1, mgr3.n_active)

          # 4. Simulation runner warmup
          sim1 = Simulation(backend; dim=1, Nx=2, Nv=(1,1,1), x_bounds=(0.0, 1.0))
          step!(sim1; dt=0.01)
      end
  end
  ```

### 2.2 Success Metrics
- **TTFX Benchmark:** Measuring first-call execution time drops from $> 15\text{ s}$ to $< 0.5\text{ s}$.
- **Zero Aqua QA Regressions:** Clean precompilation without method ambiguity, type piracy, or namespace contamination.

---

## 3. Milestone 30: 2D Kinetic Magnetosphere Engine & In-Plane Dipole Reconnection

### 3.1 Physical Setup & Mathematical Formulation
We model the interaction of a supersonic solar wind with an in-plane planetary magnetic dipole in the 2D3V phase-space domain $(x, y) \in [-L_x, L_x] \times [-L_y, L_y]$ and $(v_x, v_y, v_z) \in [-v_{\max}, v_{\max}]^3$.

```
     Solar Wind (Supersonic)                    Magnetosphere
       u_x > 0, n_0 = 1.0
       B_y < 0 (Southward IMF)                  Reconnecting
                                                Magnetopause
    ==========================                   /        \
    | --->        --->       |        Bow Shock /          \
    | --->        --->       |           |     |     /\     |
    | --->        --->       |           |     |    /  \    |   Conducting
    | --->        --->       |===========)=====[X] ( O  )   |   Planet Body
    | --->        --->       |           |     |    \  /    |   (r <= R_B)
    | --->        --->       |           |     |     \/     |
    | --->        --->       |                  \          /
    ==========================                   \        /
       x = -L_x                                    x = 0
       (Inflow)                                   (Origin)
```

1. **In-Plane Planetary Dipole Field ($\mathbf{B}_0$):**
   A line dipole or 3D equatorial-slice dipole located at the planetary origin $(x_c, y_c) = (0, 0)$ with magnetic moment $\mathbf{M} = (0, -M, 0)$ pointing southward.
   At the subsolar point on the sun-planet axis ($y = 0, x < 0$):
   $$\mathbf{B}_0(x, 0) = \left(0, \frac{M}{|x|^3}, 0\right) \quad (\text{Northward, } B_y > 0)$$
   where a core regularization radius $R_c = 0.5 R_B$ prevents singularities at $r \to 0$.

2. **Southward Interplanetary Magnetic Field (IMF):**
   The incoming solar wind carries an external magnetic field:
   $$\mathbf{B}_{\text{IMF}} = (0, -B_0, 0) \quad (\text{Southward, } B_y < 0)$$
   At the day-side magnetopause (subsolar standoff radius $x = -R_{mp}$):
   $$B_{y,\text{magnetosphere}} > 0 \quad \text{meets} \quad B_{y,\text{IMF}} < 0$$
   This establishes a sharp current sheet $\mathbf{J} = \nabla \times \mathbf{B}_1$ where magnetic reconnection is spontaneously driven.

3. **Conducting Inner Body Boundary ($r \le R_B$):**
   The planet is represented as an immersed obstacle of radius $R_B$:
   - **Electromagnetic Field Condition (`field_bc = :superconducting`):**
     Inside the body $r \le R_B$, $\mathbf{E} = 0$, $\mathbf{B}_1 = 0$, and $\psi = 0$. On the conducting surface, tangential electric field vanishes:
     $$\mathbf{E}_{\parallel} = \mathbf{E} - (\mathbf{E} \cdot \hat{\mathbf{n}})\hat{\mathbf{n}} = 0$$
   - **Particle Boundary Condition (`particle_bc = :absorbing`):**
     All ions penetrating the boundary $r \le R_B$ are absorbed, preventing unphysical particle accumulation inside the planetary interior.

4. **Supersonic Solar Wind Inflow:**
   At $x = -L_x$, a Dirichlet inflow boundary condition maintains:
   $$n_{\text{sw}} = 1.0, \quad \mathbf{u}_{\text{sw}} = (u_{\text{sw}}, 0, 0), \quad T_{\text{sw}} = T_0$$
   With $u_{\text{sw}} > c_s = \sqrt{\gamma (T_e + T_i)/m_i}$ and $u_{\text{sw}} > v_A = B_0 / \sqrt{\mu_0 \rho}$, the flow is supersonic ($M_s > 1$) and super-Alfvénic ($M_A > 1$).
   A detached **bow shock** forms upstream of the magnetopause where the solar wind abruptly compresses, heats, and deflects around the magnetic obstacle.

5. **Tunable Dipole Strength for Fast CI Execution:**
   The subsolar magnetopause standoff distance scales as:
   $$R_{mp} \approx R_B \left( \frac{B_{\text{dipole}}(R_B)}{B_{\text{IMF}}} \right)^{1/3}$$
   By parameterizing $M$ (default $M = 3\text{--}8$), the user can tune $R_{mp}$ and the peak surface gyro-frequency $\Omega_{ci,\max} = q B_{\max}/m$. A lightweight test configuration executes in $< 5\text{ seconds}$, while larger $M$ produces an extended magnetosphere for deep science explorations.

---

## 4. Milestone 31: Adaptive Time Stepping (PID CFL Controller)

### 4.1 Motivation & Method
In collisionless shocks and magnetic reconnection, localized gradients steepen dynamically:
- Across the bow shock, density and magnetic field jump by factors of $2\text{--}4$.
- At the reconnection X-line, localized Hall electric fields $E_z$ and accelerated ion jets $u_x \approx v_A$ emerge.
A fixed time step $\Delta t$ either risks CFL violations during dynamic transients or wastes computation during steady periods.

We implement an adaptive PID time-step controller:
$$\Delta t_{n+1} = \Delta t_n \cdot \min\left( \text{fac}_{\max}, \max\left( \text{fac}_{\min}, \text{fac} \cdot \left(\frac{\text{tol}}{e_n}\right)^{k_I} \left(\frac{e_{n-1}}{e_n}\right)^{k_P} \right) \right)$$
coupled with the physical CFL constraint:
$$\Delta t_{\text{CFL}} = \min_{\mathbf{x}} \left( \frac{C_{\text{cfl}} \Delta x}{\|\mathbf{u}\| + v_A + c_s}, \; \frac{C_{\text{gyro}}}{\Omega_{ci}(\mathbf{x})} \right)$$
where $C_{\text{gyro}}$ is relaxed under IMEX time stepping.

---

## 5. Milestone 32: Specialized Magnetospheric Diagnostics & Publication Visualization

### 5.1 Quantitative Space Physics Diagnostics
1. **Bow Shock & Magnetopause Standoff Tracker:**
   - Detects the subsolar bow shock position $x_{\text{bs}}$ via the maximum gradient $\max_x |\partial n / \partial x|$.
   - Detects the subsolar magnetopause position $x_{\text{mp}}$ via the magnetic field reversal point $B_y(x, 0) = 0$.
2. **Reconnection Electric Field & Rate:**
   - Evaluates the reconnection rate $\mathcal{R} = E_z^* / (v_{A,\text{in}} B_{\text{in}})$ at the subsolar X-line.
3. **Hall Magnetic Field Quadrupole:**
   - Audits the emergence of out-of-plane quadrupolar Hall magnetic field $B_z(x, y)$ flanking the reconnection site.

### 5.2 CairoMakie 4-Panel Publication Recipe
Implemented in `docs/plotting.jl` via `plot_magnetosphere_2d`:
- **Panel A:** Ion number density $n_i(x, y)$ with superimposed in-plane magnetic field streamlines $(\mathbf{B}_x, \mathbf{B}_y)$, identifying the bow shock and magnetosheath.
- **Panel B:** Total magnetic field strength $\|\mathbf{B}\|$ showing the compressed magnetopause current sheet and polar cusps.
- **Panel C:** Out-of-plane Hall magnetic field $B_z$ and reconnection electric field $E_z$ highlighting the subsolar X-line.
- **Panel D:** Bulk flow velocity magnitude $\|\mathbf{u}\|$ and Mach number $M_s$, illustrating supersonic solar wind deceleration and day-side deflection around the conducting planet.

---

## 6. Milestone 33: Verification Test Suite & Live In-Docs Demonstration Pipeline

### 6.1 Test Suite Specifications (`test/test_magnetosphere_2d.jl`)
1. **Precompilation Verification:**
   - Verify package loads with zero errors and clean TTFX reduction ($>5\times$ speedup on first step).
2. **In-Plane Dipole GCL & Solenoidal Exactness:**
   - Verify $\nabla \cdot \mathbf{B}_0 \equiv 0$ on the 2D GLL nodal grid to machine precision ($< 10^{-13}$).
3. **Conducting Boundary Verification:**
   - Confirm $\mathbf{E}_{\parallel} = 0$, $\mathbf{B}_1 = 0$, and zero particle flux across $r \le R_B$.
4. **Bow Shock & Reconnection Formation:**
   - Execute 2D magnetosphere simulation over several ion gyro-periods:
     - Verify bow shock density compression ($n_{\text{sheath}} / n_{\text{sw}} > 1.5$).
     - Verify magnetic field sign reversal at the subsolar magnetopause ($B_y < 0 \to B_y > 0$).
     - Confirm Hall $B_z$ quadrupolar symmetry across $y = 0$.
     - Verify bounded Hamiltonian energy drift and mass conservation.

### 6.2 Documentation Integration
- Add benchmark script `examples/magnetosphere_2d.jl`.
- Integrate live execution into `docs/generate_figures.jl`, outputting `docs/src/assets/figures/fig_magnetosphere_2d.png`.
- Author comprehensive physical documentation in `docs/src/demos/magnetosphere_2d.md`.

---

## 7. Implementation Roadmap & Milestones

| Milestone | Key Deliverables | Estimated Tests | Target Completion |
|---|---|---|---|
| **Milestone 29** | `PrecompileTools.jl` workflow, `@setup_workload` & `@compile_workload` in `src/PrecompileWorkload.jl`, TTFX verification. | ~15 new tests | Month 1 |
| **Milestone 30** | 2D in-plane dipole background field splitting, conducting obstacle core, supersonic inflow with southward IMF, reconnecting magnetopause. | ~35 new tests | Month 2 |
| **Milestone 31** | Adaptive PID time-step controller, wave speed & acceleration monitoring, dynamic shock time-step regulation. | ~20 new tests | Month 3 |
| **Milestone 32** | Quantitative magnetospheric diagnostics (standoff distance, reconnection rate, Hall $B_z$), 4-panel publication CairoMakie recipe. | ~20 new tests | Month 4 |
| **Milestone 33** | End-to-end unit tests `test/test_magnetosphere_2d.jl`, live VitePress documentation demo runner, full suite pass. | ~25 new tests | Month 5 |

---

## 8. Success Criteria & Verification Metrics

1. **TTFX Acceleration:** Time-to-first-step reduced from $> 15\text{ s}$ to $< 0.5\text{ s}$ without increasing test suite wall-clock overhead.
2. **Solenoidal Dipole Exactness:** Background field $\mathbf{B}_0$ satisfies $\nabla \cdot \mathbf{B}_0 = 0$ to $< 10^{-13}$ on the 2D tensor-product GLL grid.
3. **Conducting Inner Boundary Invariance:** Inside the planetary obstacle ($r \le R_B$), electric field $\mathbf{E} \equiv 0$ and perturbational field $\mathbf{B}_1 \equiv 0$ to machine precision; zero unphysical particle leakage into the core.
4. **Supersonic Bow Shock Verification:** Supersonic inflow ($M_s > 1, M_A > 1$) self-consistently produces a detached bow shock with density compression ratio $n_{\text{sheath}} / n_{\text{sw}} \in [1.5, 4.0]$ consistent with Rankine-Hugoniot MHD/kinetic jump conditions.
5. **Reconnecting Magnetopause Dynamics:** Southward IMF ($B_{y,\text{IMF}} < 0$) against northward dipole equator ($B_{y,\text{dipole}} > 0$) induces an anti-parallel current sheet with quadrupolar Hall $B_z$ and plasma jetting into the cusps.
6. **Execution Efficiency:** Default test configuration runs in $< 5\text{ seconds}$ on standard CPU, ensuring full test suite reliability in CI.
