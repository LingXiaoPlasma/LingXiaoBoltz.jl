# Phase 2 Development Blueprint: Workflow, Performance, and 2D3V Extension

## 1. Executive Evaluation of Milestone 0–4 Progress

Between Milestones 0 and 4, `VlasovDG.jl` was transformed from the architectural blueprint in [DESIGN_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/DESIGN_PLAN.md) into a fully verified, high-order, GPU-native 1D3V hybrid-Vlasov solver.

### 1.1 Summary of Accomplishments

| Component | Design Plan Target | Implementation Status | Verification & Evidence |
|---|---|---|---|
| **Discretization** | 4D DG-GLL ($p=3$, $4^4 = 256$ nodes/elem) | Implemented in [src/BasisGLL.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/BasisGLL.jl) and [src/KernelsVlasov.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/KernelsVlasov.jl) | SBP identity $MD + D^T M = B$ satisfied to $< 10^{-16}$; free-stream preservation to machine round-off. |
| **Limiter** | Branchless Zhang–Shu positivity limiter | Implemented in [src/KernelsLimiter.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/KernelsLimiter.jl) | Exact mass conservation; strictly active only when Gibbs oscillations dip below zero ($\theta = 1$ on smooth data). |
| **Time Stepping** | Coupled Shu–Osher SSP-RK3 with subcycling | Implemented in [src/TimeIntegration.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/TimeIntegration.jl) and [src/FieldSolver.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/FieldSolver.jl) | Dynamic whistler subcycling $N_{\text{sub}} = \lceil \Delta t_V / \Delta t_B \rceil$; stable field-particle momentum and energy exchange. |
| **Boundary Buffers** | Inflow, outflow, reflecting buffers | Implemented in [src/Boundaries.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/Boundaries.jl) | Open shock tube with supersonic solar wind inflow and specular wall reflection. |
| **Dynamic Sparsity** | Block-sparse activation, pruning, compaction | Implemented in [src/BlockSparse.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/BlockSparse.jl) | $64\times$ memory reduction on cold drifting beams; $4.5\times$ to $8\times$ reduction across shock compression. Bitwise parity with dense grid. |
| **Test Suite** | Comprehensive unit & benchmark suite | 497 automated tests across 13 test files | All tests pass in $<35\text{ s}$ on CPU backend; 5 publication-grade Makie figures generated. |

### 1.2 Core Architectural Invariants Validated
1. **Unified Dense / Sparse 256-Thread GPU Kernel:**
   By indexing active velocity blocks using a flat array `block_id ∈ 1:N_active` and an explicit 8-direction neighbor lookup table `neighbors[1:8, b]`, the exact same DG volume and face kernel operates seamlessly on both dense and sparse configurations without branching overhead or kernel specialization.
2. **Nodal Collocation at $\xi = \pm 1$:**
   Because GLL quadrature nodes include the element endpoints, numerical fluxes across element interfaces are computed directly from boundary nodes without polynomial extrapolation or ghost-cell interpolation halos.
3. **Spatial Sorting Invariant (`ix` order):**
   Sorting active blocks by spatial coordinate $ix$ preserves contiguous memory access during moment reduction and maximizes L2 cache hits for electromagnetic field lookups.

---

## 2. Linear Dispersion Solver Integration: `PlasmaBO.jl`

In [DESIGN_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/DESIGN_PLAN.md) §5.1, calculating analytical dispersion roots for kinetic wave verification relied on assembling the plasma dispersion function $Z(\zeta)$ using `SpecialFunctions.erfcx` and manual root finding via `Roots.jl`.

### 2.1 Role of `PlasmaBO.jl`
In the Julia space physics ecosystem, [PlasmaBO.jl](https://github.com/JuliaSpacePhysics/PlasmaBO.jl.git) provides a robust, native linear kinetic dispersion solver for multi-species magnetized and unmagnetized plasmas. It directly solves the full kinetic dielectric tensor:

$$\det \mathbf{D}(\omega, \mathbf{k}) = 0$$

### 2.2 Integration Plan for VlasovDG Verification
We will add `PlasmaBO.jl` to `test/` (and development environments) to automate quantitative dispersion benchmarks:
1. **Parallel & Oblique Alfvén / Whistler Dispersion (Test 2):**
   - Automatically query `PlasmaBO` for the complex root $\omega(k) = \omega_r(k) + i\gamma(k)$ across wave numbers $k \cdot d_i \in [0.1, 3.0]$.
   - Compare the numerical phase velocity $\omega_r / k$ and damping rates against the continuum DG-GLL simulation output.
2. **Resonant Electromagnetic Ion Beam Instability (Test 3):**
   - Input configuration: Core ion Maxwellian ($n_c = 0.98, T_c = 1$) + drifting foreshock ion beam ($n_b = 0.02, v_{db} = 5.0\, v_A, T_b = 1$) along $\mathbf{B}_0 = B_0 \hat{\mathbf{x}}$.
   - `PlasmaBO` computes the unstable right-hand resonant mode's peak growth rate $\gamma_{\max}$ and corresponding wavevector $k_{\max}$.
   - The VlasovDG solver evolves this configuration; automated tests verify that the Fourier-transformed magnetic perturbation $\hat{B}_\perp(k, t)$ grows with the predicted growth rate $\gamma_{\max} \pm 5\%$.

---

## 3. Roadmap Pillar 1: Workflow Support & Production I/O

As simulations scale in resolution and physical run time, persistent state management, standard visualization formats, and runtime observability are required.

### 3.1 Architecture of `src/IO.jl`
We will introduce a dedicated module [src/IO.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/IO.jl) providing three core workflows:

```text
src/IO.jl
├── Checkpoints (JLD2.jl)
│   ├── save_checkpoint(sim, filename; metadata)
│   └── load_checkpoint(filename, backend) -> Simulation
├── Visualization Exporters (WriteVTK.jl / HDF5.jl)
│   ├── write_vtk_fields(filename, sim) -> .vtr / .vti
│   ├── write_vtk_vdf_slice(filename, sim; slice_plane, ix)
│   └── export_hdf5_timeseries(filename, sim)
└── Diagnostics & Logging
    ├── Progress meters & CFL logging
    └── Conservation budget time-series logging
```

### 3.2 Dynamic Block-Sparse Serialization
Checkpointing a dynamic block-sparse simulation requires saving:
* Scalar simulation state: current time $t$, step count $n_{\text{step}}$, grid parameters (`PhaseGrid1D3V`).
* Spatial fields: `HybridFields1D` ($B_x, B_y, B_z, E_x, E_y, E_z, n, \mathbf{u}, P_e$).
* Velocity pool state: `pool.f`, `pool.f0`, active count `n_active`, `block_coords[:, 1:n_active]`, `neighbors[:, 1:n_active]`, and `free_list`.
* Verification: A loaded checkpoint must produce bitwise-identical subsequent time steps to an uninterrupted run.

### 3.3 VTK & ParaView Pipeline
Using `WriteVTK.jl`:
* **Macroscopic Fields:** Output 1D (and later 2D) rectilinear grids (`.vtr`) for $\mathbf{B}(x)$, $\mathbf{E}(x)$, $n(x)$, $\mathbf{u}(x)$, and pressure tensor components.
* **Phase-Space Slices (VDF):** Export 3D Cartesian velocity blocks at selected spatial probe locations $x_p$ into `.vtr` files, enabling 3D volumetric rendering of ion distribution functions (e.g., crescent distributions, reflected shock rings) directly in ParaView.

---

## 4. Roadmap Pillar 2: Performance Optimization & Integrators

### 4.1 Low-Storage 2-Register Time Stepping (33% Memory Reduction)
Currently, `PhaseSpacePool1D3V` allocates three 5D arrays:
1. `f`: Current stage distribution $u^{(s)}$.
2. `f0`: Base time-step distribution $u^n$.
3. `rhs`: Evaluation of the DG spatial/velocity operator $\mathcal{L}(u^{(s)})$.

**Optimization:**
- Implement a 2-register Low-Storage Runge–Kutta scheme (e.g. 2N 5-stage 4th-order SSP or 3-stage Shu–Osher with fused accumulation):
  $$q_1 \leftarrow f^n, \qquad q_2 \leftarrow \Delta t\, \mathcal{L}(q_1)$$
- By fusing the evaluation of the numerical flux into an update accumulator, `rhs` is eliminated.
- **Impact:** Reduces phase-space memory consumption from $3 \times \text{Size}$ to $2 \times \text{Size}$ (a **33% net reduction** in device memory), while reducing GPU global memory read/write bandwidth by 25%.

### 4.2 Overcoming the Explicit Timestepping CFL Restriction

In strongly magnetized plasma, the explicit time step is restricted by the simultaneous intersection of three physical mechanisms:
$$\Delta t \le \min \left( \Delta t_{\text{adv}}, \; \Delta t_{\text{gyr}}, \; \Delta t_{\text{whistler}} \right)$$

1. **Spatial Advection:** $\Delta t_{\text{adv}} \le \frac{C_{\text{CFL}}}{2p+1} \frac{\Delta x}{v_{\max}} \approx 0.05\text{--}0.10\,\Omega_{ci}^{-1}$.
2. **Whistler Dispersion:** $\Delta t_B \le \frac{C_B}{(p+1)^2} \frac{\Delta x^2}{d_i v_A} \approx 0.005\,\Omega_{ci}^{-1}$ (handled cleanly via $N_{\text{sub}}$ subcycling in `FieldSolver.jl`).
3. **Lorentz Gyration (Primary Bottleneck):**
   $$\Delta t_{\text{gyr}} \le \frac{C_{\text{CFL}}}{2p+1} \frac{\Delta v}{\Omega_{ci} v_{\max}} \approx 0.005\text{--}0.010\,\Omega_{ci}^{-1}$$
   Because acceleration $a_\perp = \Omega_{ci} v_\perp$ scales linearly with velocity magnitude, resolving high-energy foreshock/shock tails ($v_{\max} \sim 6\text{--}8\,v_A$) while finely resolving the core ($\Delta v \approx 0.5\,v_A$) forces $\sim 600\text{--}1200$ explicit steps per gyroperiod $\tau_{ci} = 2\pi / \Omega_{ci}$.

#### 4.2.1 Evaluated Alleviation Paradigms

```mermaid
flowchart TD
    Bottleneck["Gyration CFL: Δt ∝ Δv / (Ω_ci · v_max)"] --> M1["Method 1: Spatially-Decoupled IMEX-RK<br/>Implicit velocity solve, explicit space"]
    Bottleneck --> M2["Method 2: Velocity-Space Multi-Rate / LTS<br/>Subcycle only fast tail blocks"]
    Bottleneck --> M3["Method 3: Exact Rotational Splitting<br/>Strang Boris-like rotation in velocity space"]
    Bottleneck --> M4["Method 4: Velocity AMR / Geometric Grids<br/>Δv ∝ |v| maintains constant Δv / v"]
    Bottleneck --> M5["Method 5: Semi-Lagrangian DG (SLDG)<br/>Characteristic back-tracing across cell faces"]
```

1. **Method 1: Spatially-Decoupled Velocity IMEX-RK (Implicit-Explicit)**
   - Decomposes the Vlasov operator into non-stiff spatial advection $\mathcal{L}_x$ (explicit) and stiff Lorentz acceleration $\mathcal{L}_{\mathbf{v}}$ (implicit via DIRK stages):
     $$\frac{\partial f}{\partial t} = \underbrace{-\frac{\partial}{\partial x}(v_x f)}_{\text{Explicit (non-stiff)}} \;-\; \underbrace{\nabla_{\mathbf{v}} \cdot \left[ (\mathbf{E} + \mathbf{v} \times \mathbf{B}) f \right]}_{\text{Implicit (stiff)}}$$
   - **GPU Parallelism Highlight:** Because $\mathcal{L}_{\mathbf{v}}$ contains **zero spatial derivatives $\partial_x$**, the linear solves $(\mathbf{I} - \gamma \Delta t \mathcal{L}_{\mathbf{v}}) f^* = f^{(s)}$ are **completely decoupled and independent across all spatial nodes** $x_\alpha$. The GPU solves thousands of localized 3D velocity linear systems simultaneously in parallel without inter-cell communication.
   - **Speedup Potential:** $10\times\text{--}20\times$ increase in $\Delta t$.
2. **Method 2: Velocity-Space Multi-Rate / Local Time Stepping (LTS)**
   - Acceleration $a_\perp = \Omega_{ci} v_\perp$ is small for the core ($v \le 1.5\,v_A$) and large only for the diffuse high-velocity tail ($v > 3\,v_A$).
   - Group active blocks into velocity shells: core blocks evolve with $\Delta t_0$; intermediate blocks with $\Delta t_0 / 2$; tail blocks with $\Delta t_0 / 4$.
   - Because $>85\%$ of DOFs reside in the core, total compute and memory traffic drop by $3\times\text{--}5\times$ while keeping all kernels fully explicit and branchless.
3. **Method 3: Exact Rotational Splitting (Boris-like Velocity DG)**
   - Strang splitting between $(v_x \partial_x f + \mathbf{E} \cdot \nabla_{\mathbf{v}} f)$ and $(\mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f$.
   - Under pure magnetic acceleration, trajectories are exact rigid-body circular rotations $\mathbf{v}(t + \Delta t) = \mathbf{R}(\Omega_{ci} \Delta t \hat{\mathbf{b}}) \mathbf{v}(t)$. Stepping rotation analytically or via spectral phase-shifts decouples $\Omega_{ci}$ from the CFL condition.
4. **Method 4: Velocity-Space Non-Uniform / Geometric Grids ($\Delta v \propto |v|$)**
   - VDFs have sharp gradients near $v \approx 0$ and smooth exponential tails at high $|v|$.
   - By sizing velocity cells geometrically such that $\Delta v(v) \propto \max(v_{th}, |v|)$, the ratio $\frac{\Delta v(v)}{|v|}$ remains nearly constant, lifting the tail CFL penalty by $2\times\text{--}4\times$ while reducing total block count.
5. **Method 5: Semi-Lagrangian Discontinuous Galerkin (SLDG)**
   - Tracing GLL element boundaries backward along characteristics. Enables $C_{\text{CFL}} \sim 2\text{--}5$, but 4D/5D deformed cell tracking introduces high GPU warp divergence and memory scatter.

#### 4.2.2 Paradigm Comparison Matrix

| Method | Potential Speedup | GPU Parallelism / Locality | Mass Conservation | Positivity Limiter Fit | Architectural Complexity |
|---|---|---|---|---|---|
| **Explicit Baseline (Current)** | $1\times$ (ref) | **Optimal** (256-thread tile, 1 KiB `@localmem`) | Exact ($<10^{-15}$) | Exact (Zhang–Shu) | Simple / Validated |
| **Method 1: Spatial IMEX-RK** | **$10\times\text{--}20\times$** | **High** (spatially decoupled batched linear solves) | Exact | Requires modified projection | Moderate |
| **Method 2: Velocity LTS (Multi-rate)** | **$3\times\text{--}5\times$** | **Very High** (subcycles only outer block IDs) | Exact (buffer fluxes) | Direct fit (Zhang–Shu) | Low–Moderate |
| **Method 3: Exact Rotational Splitting** | **$5\times\text{--}10\times$** | **Moderate** (velocity rotation kernel) | Exact with conservative map | Requires bounded rotation | Moderate |
| **Method 4: Velocity AMR ($\Delta v \propto \|v\|$)** | **$2\times\text{--}4\times$** | **Optimal** (hierarchical block-sparse pool) | Exact | Direct fit (Zhang–Shu) | Low (native to BlockManager) |
| **Method 5: SLDG** | $2\times\text{--}5\times$ | **Low** (divergent tracing of deformed 4D cells) | Exact | Complex flux-corrected | High |

#### 4.2.3 Evolutionary Roadmap for CFL Alleviation
- **Tier 1 (Near-term within block-sparse framework):** Implement Velocity-Space Adaptive Grid sizing (Method 4) and Velocity Multi-Rate LTS (Method 2). Delivers an immediate $3\times\text{--}6\times$ wall-clock throughput boost while preserving our unified explicit GPU kernel.
- **Tier 2 (Medium-term algorithm):** Prototype Spatially-Decoupled Velocity IMEX-RK (Method 1) to eliminate the gyration CFL entirely for long-duration reconnection and global shock simulations.


### 4.3 GPU Hardware CI & Architecture-Specific Extensions
- Establish package extensions:
  - `ext/VlasovDGCUDAExt.jl` (CUDA backend, NVTX markers, device warp-level shuffles).
  - `ext/VlasovDGMetalExt.jl` (Apple Silicon backend, Float32 compensated summation).
  - `ext/VlasovDGAMDGPUExt.jl` (ROCm backend).
- Create automated benchmarks using `BenchmarkTools.jl` and `Chairmarks.jl` measuring:
  - Phase-space DOF updates per second (DOF/s).
  - Effective memory bandwidth (GB/s) vs. hardware theoretical maximum.
  - Occupancy and register pressure for the 256-thread tile.

---

## 5. Roadmap Pillar 3: Multi-Dimensional Spatial Extension (2D3V)

Transitioning from 1D3V to 2D3V enables the simulation of fundamental 2D space plasma phenomena: magnetic reconnection in current sheets, Kelvin–Helmholtz vortex chains, and curved bow shock rippling.

### 5.1 5D Phase-Space Topology: $(x, y, v_x, v_y, v_z)$
1. **Spatial Representation:**
   - 2D physical space $(x, y)$ discretized into quadrilateral elements $I_{ix, iy} = I_{ix}^x \times I_{iy}^y$.
   - Nodal GLL tensor product of degree $p=3$: $4 \times 4 = 16$ spatial nodes per cell.
2. **Velocity Space:**
   - 3D Cartesian velocity space $(v_x, v_y, v_z)$ represented as block-sparse pools.
3. **5D Element Block Data Structure:**
   - Each active 5D block represents: $(1 \text{ spatial cell } [4 \times 4 \text{ nodes}]) \times (1 \text{ velocity block } [4 \times 4 \times 4 \text{ nodes}])$.
   - Storage per block: $4^5 = 1024$ nodes (in Float32: $1024 \times 4 = 4\text{ KiB}$ per block).
   - Alternatively: retain 2D spatial cells with coupled 3D velocity block lists, executing a 256-thread velocity kernel parameterized by the 16 spatial nodes.

### 5.2 2D Electromagnetic Field Solver
1. **2D Faraday's Law:**
   $$\frac{\partial B_x}{\partial t} = -\frac{\partial E_z}{\partial y}, \qquad \frac{\partial B_y}{\partial t} = \frac{\partial E_z}{\partial x}, \qquad \frac{\partial B_z}{\partial t} = \frac{\partial E_x}{\partial y} - \frac{\partial E_y}{\partial x}$$
2. **Divergence Constraint Maintenance ($\nabla \cdot \mathbf{B} = 0$):**
   - Implement Hyperbolic Divergence Cleaning (Dedner et al.) or an exact Locally Divergence-Free (LDF) DG formulation on the GLL nodes.
3. **2D Generalized Ohm's Law:**
   $$\mathbf{E} = -\mathbf{u}_i \times \mathbf{B} + \frac{(\nabla \times \mathbf{B}) \times \mathbf{B}}{\mu_0 e n} - \frac{\nabla P_e}{e n} + \eta \mathbf{J} - \eta_H \nabla^2 \mathbf{J}$$

### 5.3 Spatial AMR Integration
- Couple the 2D spatial grid with hierarchical octree/quadtree structures (e.g. `P4est.jl`).
- Because the velocity blocks are managed in a flat device pool, non-conforming 2:1 mortar interfaces in physical space do not interfere with velocity-space neighbor links.

---

## 6. Implementation Phasing & Next Steps

```mermaid
timeline
    title Phase 2 Phasing & Milestones
    Milestone 5 : Workflow & IO : JLD2 Checkpoint/Restart : WriteVTK / ParaView Export : PlasmaBO Linear Dispersion Test Suite
    Milestone 6 : Performance & Acceleration : 2-Register Low-Storage Integrator : Gyration Operator Splitting : GPU Package Extensions & Profiling
    Milestone 7 : 2D3V Multi-D Architecture : 2D Spatial GLL Grid : 2D DG Faraday-Ohm Solver : 5D Phase-Space Block Pool
    Milestone 8 : 2D Kinetic Science : GEM Magnetic Reconnection : 2D Magnetosonic Shock Rippling
```

### Immediate Implementation Targets:
1. **Step 1:** Establish `plans/` directory and commit this comprehensive plan.
2. **Step 2:** Implement `src/IO.jl` with JLD2 checkpointing and WriteVTK export.
3. **Step 3:** Integrate `PlasmaBO.jl` into the verification suite for automated dispersion comparison.
4. **Step 4:** Implement the low-storage 2-register RK scheme in `src/TimeIntegration.jl`.
