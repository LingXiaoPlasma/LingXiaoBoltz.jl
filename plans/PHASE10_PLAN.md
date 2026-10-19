# Phase 10: Robust Conducting Inner Boundary Conditions on Immersed Cartesian Grids

**Goal:** Investigate, evaluate, and down-select robust numerical formulations for conducting inner boundary conditions on immersed Cartesian grids, ultimately retaining **only the method(s) that genuinely work** as clean, production options for `field_bc` in `VlasovDG.jl`.

---

## 1. Executive Summary & Design Principle

### The Core Problem
In [Phase 9](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE9_PLAN.md), the initial raw superconducting boundary (`field_bc = :superconducting`) used knife-edge boolean clamping:
$$\mathbf{E}(\mathbf{x}) = \mathbf{0}, \quad \mathbf{B}_1(\mathbf{x}) = \mathbf{0} \quad \text{for } \|\mathbf{x} - \mathbf{x}_c\| \le R_B$$

On an immersed Cartesian Discontinuous Galerkin grid (degree $p=3$), this creates an unresolved step discontinuity ($\Delta B \sim \mathcal{O}(B_{\text{ext}})$, $\Delta E \sim \mathcal{O}(u B)$) cutting arbitrarily through square elements. In high-order DG, this causes:
1. **Severe Gibbs Ringing:** Spurious spatial oscillations in $\mathbf{J} = \nabla \times \mathbf{B}$ and $\nabla \times \mathbf{E}$.
2. **Hall Current Spikes:** The singular factor $1/(q_m n)$ in generalized Ohm's law amplifies these oscillations at the boundary where density drops to $n_{\text{floor}}$.
3. **Faraday Feedback & Checkerboard Patches:** Faraday's law $\partial_t B_z = -(\nabla \times \mathbf{E})_z$ directly pumps these derivative spikes into $B_z$, generating checkerboard alternating $\pm$ square patches.

While setting `field_bc = :dielectric` eliminates this by allowing $\mathbf{B}_1$ to permeate continuously, modeling conducting obstacles (e.g., planetary metallic cores, conducting laboratory vessels, or superconducting coils) requires a mechanism to stably expel time-varying magnetic fields and induce shielding surface currents.

### Guiding Principle: Exploration, Down-Selection, and Minimal Production API
> **"We do not keep all experimental or half-working boundary methods. We explore the viable candidates, rigorously benchmark them, and down-select to keep ONLY the method(s) that actually work cleanly and robustly as permanent production options in `VlasovDG.jl`."**

The objective of Phase 10 is to replace the broken raw boolean masking with a mathematically proven, Gibbs-free conducting boundary method that runs 100% allocation-free on CPU and GPU.

---

## 2. Candidate Formulations to Investigate

```mermaid
graph TD
    A[Phase 10: Candidate Exploration] --> B[Candidate A: Smooth Brinkman Volume Penalization VPM]
    A --> C[Candidate B: Physical Resistive Diffusion Layer]
    A --> D[Candidate C: SBP Weak Nitsche Penalty Fluxes]
    
    B --> E[Benchmarking & Down-Selection Gate]
    C --> E
    D --> E
    
    E --> F[Single Winning Production Method]
    F --> G[Clean Public API: field_bc = :conducting / :dielectric]
```

### Candidate A: Smooth Brinkman Volume Penalization (VPM)
* **Formulation:** Represent the obstacle limb via a $C^2$-smooth mollifier function $\chi(\mathbf{x}) \in [0, 1]$ over a narrow transition thickness $\delta \approx 1.5\,\Delta x$:
  $$\chi(\mathbf{x}) = \begin{cases} 1 & r \le R_B - \frac{\delta}{2} \\ \frac{1}{2} \left[ 1 - \sin\left(\pi \frac{r - R_B}{\delta}\right) \right] & |r - R_B| < \frac{\delta}{2} \\ 0 & r \ge R_B + \frac{\delta}{2} \end{cases}$$
* **Penalized Electrodynamics:**
  $$\frac{\partial \mathbf{B}_1}{\partial t} = -\nabla \times \mathbf{E} - \frac{\chi(\mathbf{x})}{\tau_{\text{pen}}} \mathbf{B}_1$$
  $$\mathbf{E} = (1 - \chi(\mathbf{x})) \mathbf{E}_{\text{plasma}} + \chi(\mathbf{x}) \mathbf{E}_{\text{core}}, \quad \mathbf{E}_{\text{core}} = \frac{1}{\sigma_{\text{body}}} \mathbf{J}$$
* **Advantages:** Minimal code footprint, completely branch-free and allocation-free, fits directly into existing GLL nodal arrays without cut-cell mesh restructuring.

### Candidate B: Physical Resistive Diffusion Layer (Finite-Conductivity Mantle/Core)
* **Formulation:** Rather than an idealized zero-thickness superconductor, model the physical planetary interior transition: space ($\eta_{\text{sw}}$) $\to$ resistive crust/mantle ($\eta_{\text{mantle}}$) $\to$ highly conducting metallic core ($\sigma_{\text{core}} \gg 1$):
  $$\eta(\mathbf{x}) = \eta_{\text{sw}} + (\eta_{\text{mantle}} - \eta_{\text{sw}}) \chi(\mathbf{x})$$
* **Advantages:** Physical magnetic diffusion $\partial_t \mathbf{B} = \nabla \cdot (\eta \nabla \mathbf{B})$ naturally smooths unresolved gradients and provides physical damping against whistler mode ringing.

### Candidate C: High-Order SBP Interface Penalty Fluxes (Nitsche's Method)
* **Formulation:** Enforce $\mathbf{n} \times \mathbf{E} = \mathbf{0}$ and $\mathbf{n} \cdot \mathbf{B} = 0$ weakly through boundary penalty fluxes on cut element faces:
  $$\mathbf{F}^*(\mathbf{B}) = \mathbf{F}_{\text{central}} - \tau_B (\mathbf{n} \cdot \mathbf{B}) \mathbf{n}, \quad \mathbf{F}^*(\mathbf{E}) = \mathbf{F}_{\text{central}} - \tau_E (\mathbf{n} \times \mathbf{E}) \times \mathbf{n}$$
* **Considerations:** Mathematically rigorous with energy stability guarantees ($d\mathcal{E}/dt \le 0$), but requires geometric cut-cell face intersection queries.

---

## 3. Phased Implementation & Down-Selection Roadmap

### Milestone 34: Prototype & Validate Candidate Conducting Formulations
* **Objective:** Implement Candidate A (Brinkman Volume Penalization) and Candidate B (Physical Resistive Diffusion Layer) in [src/Obstacles.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/Obstacles.jl) and [src/FieldSolver.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/FieldSolver.jl).
* **Deliverables:**
  - $C^2$ smooth mollifier generator $\chi(\mathbf{x})$ and regularized Hall weighting $w_{\text{hall}}(\mathbf{x}) = (1 - \chi(\mathbf{x})) \frac{n}{n^2 + n_{\text{cutoff}}^2}$.
  - Penalized Faraday time derivative kernel and subcycled diffusion stage.
  - Unit tests verifying smooth spatial curls and absence of boundary spikes.

### Milestone 35: Head-to-Head Benchmark & Down-Selection Gate
* **Objective:** Perform systematic empirical comparison on 2D flow past a magnetized/conducting obstacle and down-select the winning approach.
* **Evaluation Criteria:**
  1. **Gibbs Suppression:** Does $|\nabla \times \mathbf{E}|$ remain smooth across the boundary without high-frequency ringing?
  2. **Hall Magnetic Field Smoothness:** Is $B_z$ completely free of checkerboard patches and grid-line artifacts?
  3. **Field Shielding:** Does the body effectively exclude external $\mathbf{B}_1$ perturbations ($\|\mathbf{B}_1\| \to 0$ in the core)?
  4. **Computational Efficiency:** Does the method introduce $< 10\%$ CPU/GPU runtime overhead with zero heap allocations?
  5. **Implementation Simplicity:** Is the formulation robust and maintainable without complex cut-cell topological branching?
* **Down-Selection Decision:**
  - Select the single winning method (or at most two if physically distinct, e.g. ideal conductor vs. finite-resistivity mantle).
  - Explicitly discard fragile or non-working methods to keep the codebase clean.

### Milestone 36: Clean Production Integration into `VlasovDG.jl`
* **Objective:** Integrate the winning conducting boundary method as the official production option in [src/Obstacles.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/src/Obstacles.jl) and solver kernels.
* **Deliverables:**
  - Replace the broken raw boolean masking with the winning implementation under the standard API:
    `SphericalObstacle(..., field_bc = :conducting)` (alongside `:dielectric`).
  - Seamless support across 1D3V, 2D3V, and 3D3V hybrid solvers.
  - Native `KernelAbstractions` GPU compatibility (CUDA, AMDGPU, Metal, oneAPI).

### Milestone 37: Production 2D Magnetosphere Benchmark & Documentation
* **Objective:** Validate the production conducting boundary in the full 2D planetary magnetosphere example and update documentation.
* **Deliverables:**
  - Update [examples/magnetosphere_2d.jl](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/examples/magnetosphere_2d.jl) to support both `:conducting` and `:dielectric`.
  - Regenerate publication comparison figures for the documentation.
  - Update [docs/src/demos/magnetosphere_2d.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/docs/src/demos/magnetosphere_2d.md) explaining the physical and numerical role of the conducting boundary.
  - Comprehensive unit tests in `test/test_conducting_boundaries.jl` with 100% green test pass and zero Aqua QA issues.

---

## 4. Verification Metrics & Acceptance Criteria

| Metric | Target / Acceptance Criteria |
| :--- | :--- |
| **Field Smoothness** | Zero checkerboard patches in $B_z$; smooth $C^1$ transition across the obstacle boundary. |
| **Gibbs Suppression** | Boundary $|\nabla \times \mathbf{E}|$ spikes reduced by $> 90\%$ compared to raw boolean masking. |
| **Magnetic Shielding** | $\|\mathbf{B}_1\|$ inside the conducting core reduced to $< 10\%$ of external IMF amplitude. |
| **Energy Stability** | Numerical energy generation at the interface is strictly bounded ($d\mathcal{E}_B / dt \le 0$). |
| **Minimal Production API** | Codebase retains only the verified working method(s); no dead or half-functional boundary code. |
| **Runtime Overhead** | Boundary penalization overhead $< 10\%$ of total hybrid step time; 0 runtime heap allocations. |
| **Test Suite Pass** | 100% passing test suite across all existing and new testsets with zero regressions. |
