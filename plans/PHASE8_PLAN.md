# VlasovDG.jl: Phase 8 Architecture & Implementation Plan

**Scope:** Advanced Physical Capabilities, Numerical Rigor, and High-Performance Extensions:
1. Exact Discrete Conservation Diagnostics & Invariant Auditing (Hamiltonian energy, momentum, and Casimir/entropy monitoring)
2. Conservative Kinetic Collision Operators (Lenard-Bernstein / Dougherty DG velocity discretization with exact conservation and sub-grid regularization)
3. Multidimensional (2D/3D) High-Order Poisson Solvers (Tensor-product spectral GLL and SIPG solvers for multidimensional electrostatic kinetics)
4. Curvilinear Dipolar & Mapped Coordinate Systems (Metric Jacobians, Geometric Conservation Law, and spherical obstacle conformal grids)
5. Implicit-Explicit (IMEX) Time Steppers (Diagonally Implicit Runge-Kutta for stiff gyro-acceleration and dispersive whistler waves)  
**Timeline:** Milestones 24–28  
**Status:** In Inception / Planning  
**Location:** [plans/PHASE8_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE8_PLAN.md)  
**Related Documents:** [plans/PHASE1_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE1_PLAN.md) | [plans/PHASE2_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE2_PLAN.md) | [plans/PHASE3_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE3_PLAN.md) | [plans/PHASE4_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE4_PLAN.md) | [plans/PHASE5_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE5_PLAN.md) | [plans/PHASE6_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE6_PLAN.md) | [plans/PHASE7_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE7_PLAN.md) | [plans/PROGRESS_SUMMARY.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PROGRESS_SUMMARY.md)

---

## 1. Executive Vision & Problem Statement

### 1.1 Motivation from Phase 7 & Demonstration Inspections
Through Phases 1–7, `VlasovDG.jl` has established a robust high-order Discontinuous Galerkin kinetic-ion / fluid-electron simulation framework supporting 1D3V, 2D3V, and full 3D3V geometries, dynamic block-sparse velocity grids, spatial AMR with machine-precision 2:1 mortar flux conservation, immersed obstacles, and automated publication plotting.

However, our extensive inspection of physical demonstrations and VlasovSolvers benchmarks highlighted several foundational frontiers where kinetic modeling must evolve to reach full production-scale plasma fidelity:

1. **Exact Global Conservation & Invariant Auditing:**
   - In collisionless kinetic theory, the Vlasov-Maxwell/Poisson system possesses an infinite hierarchy of conserved Casimir invariants:
     $$\mathcal{C}_p = \int f^p\,d\mathbf{x}d\mathbf{v}, \quad S = -k_B \int f \ln f\,d\mathbf{x}d\mathbf{v}$$
     alongside the total Hamiltonian energy $\mathcal{E}_{\text{kin}} + \mathcal{E}_{\text{field}} + \mathcal{E}_{\text{fluid}}$ and total momentum $\mathbf{P}$.
   - Currently, conservation tracking is ad-hoc across separate benchmarks. We need automated, Trixi-style diagnostic callbacks that audit energy exchange, Casimir conservation, and entropy production at machine precision.

2. **Sub-Grid Phase-Space Filamentation & Collisional Regularization:**
   - A fundamental challenge in Eulerian Vlasov methods is **phase mixing and filamentation**: velocity gradients grow indefinitely as $\nabla_{\mathbf{v}} f \sim t \nabla_{\mathbf{x}} f$. In the absence of physical collisions, filamentation cascades below the grid resolution $\Delta v$, eventually triggering numerical limiters or grid-scale noise.
   - Physical weakly-collisional plasmas (planetary ionospheres, exospheres, laboratory devices) require a **conservative Fokker-Planck / Dougherty / Lenard-Bernstein collision operator**:
     $$C[f] = \nu \nabla_{\mathbf{v}} \cdot \left[ (\mathbf{v} - \mathbf{u}(\mathbf{x})) f + v_{\text{th}}^2(\mathbf{x}) \nabla_{\mathbf{v}} f \right]$$
   - Discretizing this operator in DG velocity space with exact local conservation of mass, momentum, and thermal energy guarantees physical regularization, thermal equilibration, and monotonic entropy increase ($H$-theorem).

3. **Multidimensional Electrostatic Vlasov-Poisson Solver (2D & 3D):**
   - In Milestone 23, we derived an exact degree-4 polynomial antiderivative Poisson solver for 1D periodic grids, resolving Landau damping and the two-stream instability.
   - To investigate multidimensional electrostatic phenomena (2D vortex pairing, 2D electron hole dynamics, diocotron instability, and spacecraft sheath formation), we require a high-order 2D/3D Poisson solver supporting both periodic spectral tensor-product methods and Symmetric Interior Penalty Galerkin (SIPG) boundary formulations.

4. **Curvilinear & Dipolar Mapped Coordinates:**
   - Cartesian grids produce artificial "staircasing" at curved planet/moon surfaces and waste uniform resolution in dipolar fields where field-line curvature varies by orders of magnitude.
   - Introducing curvilinear coordinate mappings $\mathbf{x}(\boldsymbol{\xi})$ with exact metric Jacobians satisfying the Geometric Conservation Law (GCL) will allow field-aligned dipolar grids and conformal obstacle boundaries without metric-induced free-stream errors.

5. **Implicit-Explicit (IMEX) Time Stepping:**
   - In strongly magnetized plasmas, explicit time steps are constrained by the gyration frequency $\Delta t < C_{\text{cfl}} / \Omega_{ci}$ and whistler dispersion $\Delta t < C_{\text{cfl}} \Delta x^2 / d_i$.
   - IMEX Runge-Kutta schemes (treating non-stiff kinetic advection explicitly and stiff local Lorentz rotation / whistler diffusion implicitly) allow large macro time steps $\Delta t \gg \Omega_{ci}^{-1}$, dramatically accelerating long-term planetary simulations.

```mermaid
mindmap
  root((Phase 8 Architecture))
    Pillar 1: Invariant & Conservation Auditing
      Hamiltonian Energy Partitioning (Kinetic, Field, Fluid)
      Casimir Invariant & Entropy Tracking (H-theorem)
      Trixi-style Conservation Callback Engine
      Automated Error Budgeting in Verification Suites
    Pillar 2: Conservative Collision Operators
      Dougherty / Lenard-Bernstein DG Operator
      Exact Local Conservation (Mass, Momentum, Energy)
      Sub-Grid Filamentation Regularization
      Spitzer Resistivity & Weak Collisional Damping
    Pillar 3: Multidimensional Poisson Solvers
      2D & 3D Tensor-Product Spectral GLL Solver
      Symmetric Interior Penalty Galerkin (SIPG) Solver
      Multidimensional Electrostatic Benchmarks (2D Holes, Diocotron)
      Boundary Conditions (Dirichlet, Periodic, Open)
    Pillar 4: Curvilinear Dipolar Mappings
      Metric Jacobians & Metric Invariants (SBP-GCL)
      Dipolar Magnetospheric Flux-Tube Coordinates
      Conformal Spherical Shell Obstacle Boundaries
      Machine-Precision Free-Stream Metric Preservation
    Pillar 5: Implicit-Explicit (IMEX) Steppers
      Additive Runge-Kutta (ARK) & Diagonally Implicit (DIRK)
      Local Spatially-Decoupled Velocity Implicit Solves
      Super-CFL Stiff Gyration & Whistler Stepping
      GPU Parallel Batch Tridiagonal/Block Inversion
```

---

## 2. Milestone 24: Exact Discrete Conservation Diagnostics & Invariant Auditing

Milestone 24 formalizes a production diagnostic engine that continuously audits discrete conservation laws, Hamiltonian energy partitions, and kinetic Casimir invariants.

### 2.1 Mathematical Formulation of Invariants

For the coupled hybrid kinetic-fluid system, the continuum equations conserve:
1. **Total Number of Particles (Mass):**
   $$\mathcal{M} = \int_{\Omega_{\mathbf{x}}} \int_{\Omega_{\mathbf{v}}} f(\mathbf{x}, \mathbf{v}, t)\,d\mathbf{v}\,d\mathbf{x}$$
2. **Total Momentum:**
   $$\mathbf{P}_{\text{tot}} = \int_{\Omega_{\mathbf{x}}} m_i n_i \mathbf{u}_i\,d\mathbf{x} + \int_{\Omega_{\mathbf{x}}} \epsilon_0 (\mathbf{E} \times \mathbf{B})\,d\mathbf{x}$$
3. **Hamiltonian Energy Partition:**
   $$\mathcal{E}_{\text{tot}}(t) = \mathcal{E}_{\text{kin}}(t) + \mathcal{E}_{\text{mag}}(t) + \mathcal{E}_{\text{elec}}(t) + \mathcal{E}_{\text{fluid}}(t)$$
   where:
   - Kinetic Ion Energy: $\mathcal{E}_{\text{kin}} = \frac{1}{2} m_i \int_{\Omega_{\mathbf{x}}} \int_{\Omega_{\mathbf{v}}} |\mathbf{v}|^2 f(\mathbf{x}, \mathbf{v}, t)\,d\mathbf{v}\,d\mathbf{x}$
   - Magnetic Field Energy: $\mathcal{E}_{\text{mag}} = \frac{1}{2 \mu_0} \int_{\Omega_{\mathbf{x}}} |\mathbf{B}(\mathbf{x}, t)|^2\,d\mathbf{x}$
   - Electrostatic Field Energy: $\mathcal{E}_{\text{elec}} = \frac{\epsilon_0}{2} \int_{\Omega_{\mathbf{x}}} |\mathbf{E}(\mathbf{x}, t)|^2\,d\mathbf{x}$
   - Electron Fluid Thermal Energy: $\mathcal{E}_{\text{fluid}} = \frac{1}{\gamma_e - 1} \int_{\Omega_{\mathbf{x}}} P_e(\mathbf{x}, t)\,d\mathbf{x}$
4. **Casimir Invariants & Kinetic Entropy:**
   $$\mathcal{C}_2 = \frac{1}{2} \int_{\Omega_{\mathbf{x}}} \int_{\Omega_{\mathbf{v}}} f^2\,d\mathbf{v}\,d\mathbf{x}, \qquad S_{\text{kin}} = -k_B \int_{\Omega_{\mathbf{x}}} \int_{\Omega_{\mathbf{v}}} f \ln(f + \epsilon)\,d\mathbf{v}\,d\mathbf{x}$$

### 2.2 SBP Discrete Quadrature & Metric Exactness
Because the GLL nodal basis satisfies the Summation-By-Parts property with strictly diagonal mass matrices $M = \text{diag}(w)$, spatial and velocity integrals are computed with spectral accuracy:
$$\int_{\Omega_{\mathbf{x}}} \psi(\mathbf{x})\,d\mathbf{x} = \sum_{e=1}^{N_e} \sum_{\alpha=1}^{p+1} w_\alpha J_e \psi(\mathbf{x}_\alpha^e)$$

### 2.3 Diagnostic Callbacks Architecture
We implement specialized callbacks in `src/Diagnostics.jl`:
- `ConservationCallback`: Tracks relative mass drift $(\mathcal{M}(t) - \mathcal{M}(0))/\mathcal{M}(0)$, total momentum drift, and energy partition.
- `CasimirCallback`: Records $L_2$ norm and entropy evolution.
- `EnergyAuditPlotter`: Automates Makie rendering of energy exchange curves ($\Delta \mathcal{E}_{\text{kin}}$ vs $\Delta \mathcal{E}_{\text{field}}$), verifying Poynting theorem balance:
  $$\frac{d \mathcal{E}_{\text{field}}}{dt} = -\int \mathbf{J} \cdot \mathbf{E}\,d\mathbf{x} = -\frac{d \mathcal{E}_{\text{kin}}}{dt}$$

---

## 3. Milestone 25: Conservative Kinetic Collision Operators & Sub-Grid Regularization

Milestone 25 introduces physical weakly-collisional regularization into the kinetic Vlasov DG operator, eliminating unresolvable sub-grid filamentation.

### 3.1 Dougherty (Lenard-Bernstein) Kinetic Collision Operator
The Dougherty collision operator models velocity diffusion and dynamical friction driving $f$ toward a local Maxwellian:
$$C_D[f] = \nu_{\text{coll}} \sum_{j=1}^3 \frac{\partial}{\partial v_j} \left[ (v_j - u_j(\mathbf{x})) f + v_{\text{th}}^2(\mathbf{x}) \frac{\partial f}{\partial v_j} \right]$$
where:
- $\mathbf{u}(\mathbf{x}) = \frac{1}{n(\mathbf{x})} \int \mathbf{v} f\,d\mathbf{v}$ is the local bulk flow velocity.
- $v_{\text{th}}^2(\mathbf{x}) = \frac{1}{3 n(\mathbf{x})} \int |\mathbf{v} - \mathbf{u}|^2 f\,d\mathbf{v}$ is the local thermal speed squared.
- $\nu_{\text{coll}}$ is the collision frequency.

### 3.2 Discrete Conservation Enforcement
Standard numerical approximations of second-order diffusion can leak mass, momentum, or energy. We formulate a **conservative DG projection**:
1. Evaluate the unprojected DG collision RHS: $\mathcal{R}_{\text{raw}} = C_D^{\text{DG}}[f]$ using symmetric interior penalty fluxes in velocity space.
2. Formulate the local Lagrange multiplier correction:
   $$\mathcal{R}_{\text{cons}}(\mathbf{v}) = \mathcal{R}_{\text{raw}}(\mathbf{v}) - \left( \lambda_0 + \boldsymbol{\lambda}_1 \cdot \mathbf{v} + \lambda_2 |\mathbf{v}|^2 \right) f_M(\mathbf{v})$$
   where the $5 \times 5$ linear system for $\boldsymbol{\lambda}$ guarantees:
   $$\int_{\Omega_{\mathbf{v}}} \mathcal{R}_{\text{cons}}(\mathbf{v}) \begin{pmatrix} 1 \\ \mathbf{v} \\ |\mathbf{v}|^2 \end{pmatrix} d\mathbf{v} \equiv \mathbf{0} \quad \text{to machine precision } (< 10^{-14})$$

### 3.3 Physical Verification
- **Maxwellian Relaxation:** Verify that any non-equilibrium distribution (bi-Maxwellian with $T_\perp \neq T_\parallel$, drifting bump-on-tail) relaxes to a stationary isotropic Maxwellian at rate $\nu_{\text{coll}}$.
- **Entropy Growth ($H$-Theorem):** Verify monotonic increase of kinetic entropy:
  $$\frac{dS_{\text{kin}}}{dt} = -\int \ln f \, C_D[f]\,d\mathbf{x}d\mathbf{v} \ge 0$$
- **Filamentation Suppression in Landau Damping:** Show that weak collisions ($\nu \sim 10^{-3}\,\omega_{pe}$) smooth fine velocity filaments while preserving the macroscopic collisionless damping rate $\gamma_L$ during early times.

---

## 4. Milestone 26: Multidimensional (2D & 3D) High-Order Poisson Solvers

Milestone 26 generalizes our 1D degree-4 polynomial antiderivative solver to 2D and 3D electrostatic kinetic simulations.

### 4.1 Tensor-Product GLL Spectral Poisson Solver (Periodic / Box Domains)
For periodic or homogeneous Dirichlet domains on regular grids, we exploit the tensor-product structure of the degree-$p$ GLL basis:
$$-\left( \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2} \right) \Phi = \rho(x, y)$$
1. **1D GLL Laplacian Decomposition:** The 1D SBP second-derivative operator with collocated mass matrix $M$ is decomposed via generalized eigensystem:
   $$K_{1D} V = M V \Lambda$$
   where $\Lambda$ is a diagonal eigenvalue matrix and $V$ is orthogonal: $V^T M V = I$.
2. **Fast Tensor-Product Diagonalization:** Transform charge density $\tilde{\rho} = (V^T \otimes V^T) (M \otimes M) \rho$.
3. **Direct Inversion:** Divide by the sum of eigenvalues:
   $$\tilde{\Phi}_{i, j} = \frac{\tilde{\rho}_{i, j}}{\lambda_i + \lambda_j}$$
4. **Backward Transform:** $\Phi = (V \otimes V) \tilde{\Phi}$.
5. **Electric Field Evaluation:** Compute $\mathbf{E} = -\nabla \Phi$ via exact SBP differentiation $D \Phi$.

### 4.2 Symmetric Interior Penalty Galerkin (SIPG) Solver (Arbitrary Boundaries)
For domains with embedded obstacles or non-periodic walls, we formulate the discontinuous weak form:
$$\sum_e \int_{\Omega_e} \nabla \Phi \cdot \nabla \psi\,d\Omega - \sum_f \int_{\Gamma_f} \left( \{\!\{\nabla \Phi\}\!\} \cdot [[\psi]] + \{\!\{\nabla \psi\}\!\} \cdot [[\Phi]] - \frac{\sigma}{h_f} [[\Phi]] \cdot [[\psi]] \right) d\Gamma = \int \rho \psi\,d\Omega$$
where the interior penalty parameter $\sigma = (p+1)(p+2)$ guarantees coercivity and optimal $O(h^{p+1})$ convergence.

### 4.3 Multidimensional Benchmarks
- **2D Two-Stream Instability & Vortex Roll-up:** Counter-streaming sheets rolling up into a 2D array of phase-space vortices.
- **2D Kelvin-Helmholtz Electrostatic Instability:** Velocity shear in a non-neutral plasma driving vortex pairing and charge clumps.
- **Diocotron Instability:** Annular electron beam in a guide field undergoing azimuthal filamentation and breakup.

---

## 5. Milestone 27: Curvilinear Dipolar & Mapped Coordinate Systems

Milestone 27 equips `VlasovDG.jl` with curvilinear coordinate transformations, eliminating grid staircasing around planetary bodies and matching field-aligned dipolar flux tubes.

### 5.1 Metric Transformations & The Geometric Conservation Law (GCL)
Let $\mathbf{x} = \mathbf{X}(\boldsymbol{\xi})$ map reference coordinates $\boldsymbol{\xi} \in [-1, 1]^d$ to physical curvilinear coordinates.
- **Metric Jacobian:** $J = \det\left(\frac{\partial \mathbf{x}}{\partial \boldsymbol{\xi}}\right)$.
- **Contravariant Metric Vectors:** $J \mathbf{a}^i = \nabla_{\mathbf{x}} \xi_i$.
- **Transformed Kinetic Equation:**
  $$\frac{\partial (J f)}{\partial t} + \sum_{i=1}^{d_x} \frac{\partial}{\partial \xi_i} \left( J \mathbf{a}^i \cdot \mathbf{v} f \right) + \sum_{j=1}^{d_v} \frac{\partial}{\partial v_j} \left( J a_j^{\text{acc}} f \right) = 0$$
- **Metric Invariant Satisfaction (GCL):**
  To guarantee that a uniform distribution $f \equiv \text{const}$ remains strictly constant in time, the metric terms must satisfy discrete metric identities:
  $$\sum_{i=1}^{d_x} D_i (J \mathbf{a}^i) \equiv \mathbf{0} \quad \text{to machine precision } (< 10^{-14})$$
  We implement Thomas-Peraire metric invariant projections on GLL nodes.

### 5.2 Conformal Obstacle & Dipolar Mappings
1. **Spherical Conformal Boundary Layer:**
   A radial coordinate mapping $r(\xi) = R_{\text{obs}} + \Delta r \frac{\sinh(\alpha \xi)}{\sinh(\alpha)}$ that clusters GLL nodes smoothly against the obstacle limb, resolving thin plasma sheaths without Cartesian staircasing.
2. **Dipolar Magnetic Flux-Tube Coordinate System:**
   Coordinates aligned with magnetic $L$-shells: $\mu = \cos\theta / r^2, \chi = r / \sin^2\theta, \phi$, ensuring the background dipole field $\mathbf{B}_0$ is purely aligned with one coordinate axis.

---

## 6. Milestone 28: Implicit-Explicit (IMEX) Time Steppers for Stiff Dispersive & Gyro Kinetics

Milestone 28 enables super-CFL time integration for magnetized space physics where high-frequency gyromotion or whistler dispersion constrains explicit stepping.

### 6.1 IMEX Formulation
We partition the semidiscrete system into non-stiff advection $\mathcal{F}_{\text{exp}}$ and stiff acceleration/dispersion $\mathcal{F}_{\text{imp}}$:
$$\frac{df}{dt} = \mathcal{F}_{\text{exp}}(f) + \mathcal{F}_{\text{imp}}(f)$$
- **Explicit Operator:** Spatial advection $\mathbf{v} \cdot \nabla_{\mathbf{x}} f$.
- **Implicit Operator:** Lorentz force acceleration $\frac{q}{m} (\mathbf{E} + \mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f$ and magnetic diffusion $\eta \nabla^2 \mathbf{B}$.

### 6.2 Spatially-Decoupled Velocity Inversion
Crucially, the Lorentz force operator in velocity space does **not** couple different spatial positions $\mathbf{x}$:
For each spatial quadrature node $\mathbf{x}_{\alpha}$, the implicit stage equation:
$$f^{(i)} - \gamma \Delta t \mathcal{F}_{\text{imp}}(f^{(i)}) = f^*$$
is a **purely local linear solve in velocity space $(v_x, v_y, v_z)$** of dimension $(p+1)^3 = 64$ (or across sparse blocks).
- Because there is zero spatial coupling, all $N_{\text{spatial}}$ linear systems can be solved **completely independently and in parallel on GPU**.
- We implement batched small-matrix LU/GMRES solvers via `KernelAbstractions.jl` and `StaticArrays.jl`, achieving near-zero latency.

### 6.3 Additive Runge-Kutta Schemes
We implement:
- **ARK2 (Ascher-Ruuth-Spiteri 2nd-order):** 3-stage L-stable DIRK with low memory footprint.
- **ARK3 (Kennedy-Carpenter 3rd-order):** High-order temporal accuracy for precise wave dispersion.

---

## 7. Implementation Roadmap & Milestones

| Milestone | Key Deliverables | Estimated Tests | Target Completion |
|---|---|---|---|
| **Milestone 24** | Discrete conservation callbacks (`ConservationCallback`, `CasimirCallback`), Poynting energy partition tracking, automated verification tests. | ~35 new tests | Month 1 |
| **Milestone 25** | Dougherty collision operator `dougherty_collision_step!`, conservative projection kernel, $H$-theorem verification, collisional Landau damping demo. | ~45 new tests | Month 2 |
| **Milestone 26** | Multidimensional 2D/3D spectral tensor-product Poisson solver, SIPG Poisson solver, 2D two-stream and diocotron benchmarks. | ~40 new tests | Month 3 |
| **Milestone 27** | Curvilinear coordinate transformations, SBP metric identities (GCL), spherical obstacle conformal mapping, dipolar flux-tube mesh. | ~50 new tests | Month 4 |
| **Milestone 28** | IMEX Additive Runge-Kutta engine (`imex_ark2_step!`), batched GPU velocity solvers, super-CFL gyro-acceleration verification. | ~40 new tests | Month 5 |

---

## 8. Success Criteria & Verification Metrics

1. **Conservation Fidelity:** Total mass conserved to $< 10^{-14}$; total energy drift bounded within time-stepper truncation error without artificial dissipation.
2. **Collisional Monotonicity:** Kinetic entropy $S_{\text{kin}}$ non-decreasing ($dS/dt \ge 0$) under Dougherty collisions; bi-Maxwellian temperatures equilibrate at exact analytical rate $\nu$.
3. **Multidimensional Poisson Parity:** 2D spectral Poisson solver converges with $O(h^{p+1})$ spectral accuracy; 2D phase-space vortices remain coherent and symmetric.
4. **Free-Stream Metric Exactness:** Curvilinear grids preserve uniform distributions $f \equiv \text{const}$ to $< 10^{-14}$ regardless of mesh distortion.
5. **IMEX Acceleration:** IMEX stepper remains unconditionally stable for $\Omega_{ci} \Delta t > 10$, delivering $>5\times$ wall-clock speedup over explicit stepping in strong magnetic fields.
6. **Codebase Health:** Zero regressions in existing 26 test sets (maintaining 100% green passing status) and clean documentation build under `DocumenterVitepress.jl`.
