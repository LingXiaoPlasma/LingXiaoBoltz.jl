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

### 4.2 Gyration CFL Alleviation: $\mathbf{v} \times \mathbf{B}$ Operator Splitting
In strongly magnetized plasma, the explicit time step is restricted by:
$$\Delta t_{\text{gyr}} \le \frac{C_{\text{CFL}}}{2p+1} \frac{\Delta v}{\Omega_{ci} v_{\max}}$$

**Mitigation Strategies:**
1. **Strang Operator Splitting for Gyration:**
   - Split the Vlasov operator into:
     - Substep 1: Spatial advection $v_x \partial_x f$ and electric acceleration $E \cdot \nabla_{\mathbf{v}} f$.
     - Substep 2: Pure magnetic rotation $(\mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f$.
   - Because magnetic rotation is volume-preserving and analytically exact in velocity space, Substep 2 can be solved using an exact phase-rotation mapping or an exponential velocity-space integrator, decoupling $\Delta t$ from $\Omega_{ci}$.
2. **Velocity Shell Subcycling:**
   - Velocity blocks at low $|v|$ experience much smaller acceleration $a = \mathbf{v} \times \mathbf{B}$ than high-energy tail blocks. Active blocks can be subcycled based on velocity magnitude.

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
