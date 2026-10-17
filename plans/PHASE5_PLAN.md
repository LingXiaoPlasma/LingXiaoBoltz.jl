# VlasovDG.jl: Phase 5 Architecture & Implementation Plan

**Scope:** Full 3D3V Phase-Space Architecture, Magnetic Field Splitting ($\mathbf{B}_0 + \mathbf{B}_1$), Outer & Inner Obstacle Boundary Conditions, and 3D Global Mini-Magnetosphere Benchmark  
**Timeline:** Milestones 14–16  
**Status:** Complete (Milestones 14–16 Fully Implemented & Verified)  
**Location:** [plans/PHASE5_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE5_PLAN.md)  
**Related Documents:** [plans/PHASE1_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE1_PLAN.md) | [plans/PHASE2_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE2_PLAN.md) | [plans/PHASE3_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE3_PLAN.md) | [plans/PHASE4_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE4_PLAN.md) | [plans/PROGRESS_SUMMARY.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PROGRESS_SUMMARY.md)

---

## 1. Executive Vision for Phase 5

Following the successful completion of Phases 1–4—which established the 1D3V/2D3V kinetic DG engines, block-sparse velocity grids, multi-rate LTS, Boris rotational splitting, quadtree spatial AMR, multi-species kinetics, modern DocumenterVitepress documentation, and distributed MPI harnesses verified across 726 passing tests—**Phase 5** tackles the premier architectural and physical frontier of kinetic space plasma simulation: **Full 3D3V Phase Space with Complex Boundary Conditions and Intrinsic Field Splitting**.

Simulating realistic space weather interactions—such as planetary magnetospheres (Earth, Mercury, Ganymede), unmagnetized body wakes (Moon, asteroids), and spacecraft charging—requires two foundational physical capabilities:
1. **Intrinsic Magnetic Field Splitting ($\mathbf{B} = \mathbf{B}_0 + \mathbf{B}_1$):** Separates the time-invariant planetary dipole or strong background magnetic field $\mathbf{B}_0(\mathbf{x})$ from the dynamic plasma-generated perturbation field $\mathbf{B}_1(\mathbf{x}, t)$. This completely avoids numerical dissipation and grid-resolution bottlenecks near $1/r^3$ dipole singularities.
2. **Comprehensive Outer & Inner Obstacle Boundary Conditions:** Handles super-Alfvénic plasma inflow/outflow at outer domain edges, alongside immersed physical obstacles (planets, moons, spacecraft) with particle absorption/reflection and conducting/dielectric surface electrodynamics.
3. **Full 3D3V Phase-Space Architecture (6D Kinetic System):** Extends the nodal GLL Summation-By-Parts Discontinuous Galerkin formulation to 3D physical space $(x, y, z)$ and 3D velocity space $(v_x, v_y, v_z)$, unlocking fully three-dimensional kinetic turbulence, magnetic reconnection flux ropes, and curved bow shock physics.

```mermaid
mindmap
  root((Phase 5 Pillars))
    Pillar 1: Intrinsic Field Splitting
      Static Dipole / Background B0(x)
      Evolved Plasma Perturbation B1(x, t)
      Analytic Curl-Free Property (div B0 = 0, curl B0 = 0)
      Singularity-Free Generalized Ohm's Law
    Pillar 2: Outer & Inner Boundary System
      Outer Inflow / Outflow / Conducting / Periodic
      Immersed Spherical Obstacle Body (Radius RB)
      Surface Particle Neutralization / Reflection / Emission
      Surface Electrodynamics (Conducting Core vs Dielectric)
    Pillar 3: Full 3D3V Phase Space (6D)
      3D Spatial Grid & 3D Vector Fields
      12-Face Upwind 6D DG Advection Kernels
      Parallel 3D3V Moment Reductions
      3D3V Boris Splitting & Zhang-Shu Limiter
    Pillar 4: Production Science Benchmark
      3D Global Mini-Magnetosphere Benchmark
      Curved Bow Shock & Magnetopause Standoff
      Cusps & Magnetotail Reconnection Flux Ropes
```

---

## 2. Milestone 14: Magnetic Field Splitting ($\mathbf{B}_0 + \mathbf{B}_1$) & Outer/Inner Obstacle Boundary Conditions

### 2.1 Physics & Mathematics of Magnetic Field Splitting
In planetary and astrophysical environments, the total magnetic field $\mathbf{B}(\mathbf{x}, t)$ is dominated near the body by a strong, static internal dynamo field $\mathbf{B}_0(\mathbf{x})$ (e.g., Earth's dipole $B_0 \sim 30{,}000\text{ nT}$ vs solar wind perturbation $B_1 \sim 5\text{--}20\text{ nT}$). Resolving $\mathbf{B}_0$ on a discretized numerical mesh causes severe artificial dissipation, grid anisotropy, and massive errors in $\nabla \times \mathbf{B}_0$.

We decompose the magnetic field into:
$$\mathbf{B}(\mathbf{x}, t) = \mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$$
where:
* $\mathbf{B}_0(\mathbf{x})$ is time-independent ($\partial \mathbf{B}_0 / \partial t = 0$), divergence-free ($\nabla \cdot \mathbf{B}_0 = 0$), and current-free in the computational plasma domain ($\nabla \times \mathbf{B}_0 = 0$).
* $\mathbf{B}_1(\mathbf{x}, t)$ is the dynamic, plasma-generated perturbation field evolved by the solver.

#### Analytical Dipole Formulation
For a planetary dipole with magnetic moment vector $\mathbf{M} = (M_x, M_y, M_z)$ centered at $\mathbf{x}_D = (x_D, y_D, z_D)$:
$$\mathbf{r} = \mathbf{x} - \mathbf{x}_D, \qquad r = \|\mathbf{r}\|$$
$$\mathbf{B}_0(\mathbf{x}) = \frac{\mu_0}{4\pi} \left[ \frac{3(\mathbf{M} \cdot \mathbf{r})\mathbf{r}}{r^5} - \frac{\mathbf{M}}{r^3} \right]$$
In normalized hybrid units ($\mu_0 / 4\pi = 1$):
$$\mathbf{B}_0(\mathbf{x}) = \frac{3(\mathbf{M} \cdot \mathbf{r})\mathbf{r}}{r^5} - \frac{\mathbf{M}}{r^3}$$
To prevent numerical singularity inside the inner body $r < R_B$, $\mathbf{B}_0$ is regularized or evaluated strictly outside the obstacle core.

#### Reformulated Maxwell–Faraday & Dedner GLM Evolution
Because $\partial \mathbf{B}_0 / \partial t = 0$ and $\nabla \cdot \mathbf{B}_0 = 0$, Faraday's law with hyperbolic divergence cleaning evolves **only $\mathbf{B}_1$ and $\psi$**:
$$\frac{\partial \mathbf{B}_1}{\partial t} = -\nabla \times \mathbf{E} - \nabla \psi$$
$$\frac{\partial \psi}{\partial t} = -c_h^2 \nabla \cdot \mathbf{B}_1 - \frac{c_h^2}{c_p^2} \psi$$
Strict magnetic flux conservation is preserved: if $\nabla \cdot \mathbf{B}_1 = 0$, then $\nabla \cdot \mathbf{B} = \nabla \cdot (\mathbf{B}_0 + \mathbf{B}_1) = 0$ everywhere to machine precision.

#### Reformulated Generalized Ohm's Law
Since $\nabla \times \mathbf{B}_0 = 0$ in the plasma domain, the total current density is evaluated strictly from the perturbation field:
$$\mathbf{J} = \frac{\nabla \times \mathbf{B}}{\mu_0} = \frac{\nabla \times \mathbf{B}_1}{\mu_0}$$
The electric field is computed using total $\mathbf{B} = \mathbf{B}_0 + \mathbf{B}_1$:
$$\mathbf{E} = -\mathbf{u}_e \times (\mathbf{B}_0 + \mathbf{B}_1) - \frac{\nabla P_e}{e n_e} + \eta \mathbf{J}, \qquad \mathbf{u}_e = \frac{\mathbf{J}_i - \nabla \times \mathbf{B}_1 / \mu_0}{e n_e}$$

#### Reformulated Vlasov Acceleration & Boris Rotation
The Lorentz acceleration in the kinetic Vlasov equation uses total field $\mathbf{B}$:
$$\mathbf{a}(\mathbf{x}, \mathbf{v}, t) = \frac{q}{m} \left[ \mathbf{E}(\mathbf{x}, t) + \mathbf{v} \times \left(\mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)\right) \right]$$
Boris operator splitting uses the exact local cyclotron frequency:
$$\Omega_{c}(\mathbf{x}, t) = \frac{q}{m} \|\mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)\|, \qquad \hat{\mathbf{b}}(\mathbf{x}, t) = \frac{\mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)}{\|\mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)\|}$$

---

### 2.2 Comprehensive Outer Boundary Conditions
We introduce a unified, trait-based boundary condition interface supporting directional boundary assignment on physical domain faces:

```julia
abstract type AbstractBoundaryCondition end

struct InflowBoundary{FT} <: AbstractBoundaryCondition
    n0::FT
    u0::SVector{3, FT}
    T0::FT
    B1_ext::SVector{3, FT}
end

struct OutflowBoundary <: AbstractBoundaryCondition end
struct PeriodicBoundary <: AbstractBoundaryCondition end
struct ConductingWallBoundary <: AbstractBoundaryCondition end
```

* **Inflow Boundary:** Prescribes incoming shifted Maxwellian distribution on inward-pointing characteristics ($\mathbf{v} \cdot \hat{\mathbf{n}} < 0$). Prescribes upstream $\mathbf{B}_1 = \mathbf{B}_{1, \text{ext}}$ and tangential $\mathbf{E}$.
* **Outflow (Non-Reflecting / Absorbing):** Extrapolates distribution function on outward characteristics ($\mathbf{v} \cdot \hat{\mathbf{n}} > 0$) with $f_{\text{ghost}} = f_{\text{internal}}$, and zero incoming distribution ($f_{\text{ghost}} = 0$ for $\mathbf{v} \cdot \hat{\mathbf{n}} < 0$). Zero-gradient Neumann condition on electromagnetic fields.
* **Conducting Wall:** Enforces specular elastic reflection on particles: $\mathbf{v}^* = \mathbf{v} - 2(\mathbf{v} \cdot \hat{\mathbf{n}})\hat{\mathbf{n}}$. Enforces $\mathbf{E} \times \hat{\mathbf{n}} = 0$ and $\mathbf{B}_1 \cdot \hat{\mathbf{n}} = 0$.

---

### 2.3 Inner Obstacle Boundary Conditions (Planets, Moons, Spacecraft)
We model an immersed obstacle (radius $R_B$ centered at $\mathbf{x}_B$):
$$\phi(\mathbf{x}) = \|\mathbf{x} - \mathbf{x}_B\| - R_B$$

```julia
struct SphericalObstacle{FT}
    center::SVector{3, FT}
    radius::FT
    particle_bc::Symbol      # :absorbing, :specular, :thermal_emission
    field_bc::Symbol         # :superconducting, :dielectric, :resistive
    core_resistivity::FT
    surface_temp::FT
end
```

#### Particle Surface Interaction
For nodes on or within the obstacle boundary ($r \le R_B$):
1. **Absorbing Surface (Lunar/Asteroid Wake):**
   Any ion impacting the surface ($\mathbf{v} \cdot \hat{\mathbf{n}} < 0$, where $\hat{\mathbf{n}} = (\mathbf{x} - \mathbf{x}_B)/r$ is outward unit normal) is absorbed and removed. Outward emitted distribution is zero ($f = 0$). This naturally drives wake cavity formation and downstream ambipolar electric fields.
2. **Specular / Diffuse Reflection:**
   Reflects incoming flux back into the domain with elastic or thermal Maxwellian velocity distribution.
3. **Photo-Ion / Exospheric Emission:**
   Injects neutral-outgassed or photo-ionized plasma on the sunlit hemisphere ($\mathbf{x} \cdot \hat{\mathbf{x}}_{\text{sun}} > 0$).

#### Electromagnetic Obstacle Electrodynamics
1. **Superconducting Core / Perfect Conductor:**
   Enforces $\mathbf{B}_1 \cdot \hat{\mathbf{n}} = 0$ and $\mathbf{E} \times \hat{\mathbf{n}} = 0$ at $r = R_B$. Excludes external magnetic field from penetrating into the core (induced diamagnetic shielding).
2. **Dielectric / Insulating Body (e.g. Moon):**
   Magnetic field diffuses freely through the body ($\mathbf{J} = 0$ inside $r < R_B$). $\mathbf{B}_1$ passes through with continuous tangential and normal components.

---

## 3. Milestone 15: Full 3D3V Phase-Space Architecture & 6D Kinetic Solvers

Milestone 15 scales `VlasovDG.jl` to full **6-dimensional kinetic phase space**: $\mathbf{x} = (x, y, z)$, $\mathbf{v} = (v_x, v_y, v_z)$.

### 3.1 6D Phase-Space Grid & Memory Architecture
* **DG-GLL Tensor Product:** Each element possesses $4 \times 4 \times 4 \times 4 \times 4 \times 4 = 4096$ collocation nodes.
* **Collocated Mass Matrix:** Diagonal mass matrix $M_{6D} = M_x \otimes M_y \otimes M_z \otimes M_{vx} \otimes M_{vy} \otimes M_{vz}$ guarantees strict SBP energy stability with zero mass matrix inversion cost.
* **Data Structures:**
  - `PhaseGrid3D3V{FT}`: Spatial coordinates, element boundaries, 12-face neighbor connectivity table ($\pm x, \pm y, \pm z, \pm v_x, \pm v_y, \pm v_z$).
  - `HybridFields3D{FT}`: 3D field arrays for $B_{x1}, B_{y1}, B_{z1}, \psi, E_x, E_y, E_z, n_i, \mathbf{u}_i, \mathbf{J}_i, P_e$ with layout `(4, 4, 4, Nx, Ny, Nz)`.
  - `PhaseSpacePool3D3V{FT}`: Contiguous 6D distribution function storage `(4, 4, 4, 4, 4, 4, N_blocks)` with active block lifecycle manager.

```mermaid
classDiagram
    class PhaseGrid3D3V {
        +Int Nx, Ny, Nz
        +Int Nvx, Nvy, Nvz
        +Tuple x_bounds, y_bounds, z_bounds
        +Tuple vx_bounds, vy_bounds, vz_bounds
        +Bool periodic_x, periodic_y, periodic_z
    }
    class HybridFields3D {
        +Array Bx1, By1, Bz1
        +Array psi
        +Array Ex, Ey, Ez
        +Array rho, Jx, Jy, Jz
        +Array Pe
    }
    class PhaseSpacePool3D3V {
        +Array f_active
        +Array f_stage
        +BlockManager mgr
    }
    PhaseGrid3D3V <-- HybridFields3D
    PhaseGrid3D3V <-- PhaseSpacePool3D3V
```

---

### 3.2 6D Kinetic Vlasov DG Advection Kernels
The 6D Vlasov equation in conservative form:
$$\frac{\partial f}{\partial t} + \nabla_{\mathbf{x}} \cdot (\mathbf{v} f) + \nabla_{\mathbf{v}} \cdot (\mathbf{a} f) = 0$$
where $\mathbf{a} = \frac{q}{m} (\mathbf{E} + \mathbf{v} \times (\mathbf{B}_0 + \mathbf{B}_1))$.

* **12-Face Upwind Fluxes:** Evaluates numerical fluxes across all 12 bounding hyperfaces ($\pm x, \pm y, \pm z, \pm v_x, \pm v_y, \pm v_z$) using Rusanov / Lax-Friedrichs fluxes.
* **Volume Differentiation:** Evaluated via tensor contractions with 1D strong differentiation matrix $D \in \mathbb{R}^{4 \times 4}$.
* **KernelAbstractions GPU Tiles:** Workgroups of 256 threads processing $4 \times 4 \times 4 = 64$ velocity sub-tiles with register-level accumulation and $<4\text{ KiB}$ local shared memory.

---

### 3.3 3D Field Solver & Dedner GLM Divergence Cleaning
* **3D SBP Derivatives:** Implements `spatial_derivative_gll_3d_x!`, `_y!`, and `_z!` with simultaneous approximation term (SAT) jump penalties at element boundaries.
* **Faraday-GLM Hyperbolic System:**
  $$\frac{\partial \mathbf{B}_1}{\partial t} = -\nabla \times \mathbf{E} - \nabla \psi, \qquad \frac{\partial \psi}{\partial t} = -c_h^2 \nabla \cdot \mathbf{B}_1 - \frac{c_h^2}{c_p^2} \psi$$
  Guarantees hyperbolic damping and isotropic advection of divergence errors away from current sheets and obstacles at wave speed $c_h$.
* **3D Generalized Ohm's Law:** Collocated evaluation of Hall term $(\mathbf{J} \times \mathbf{B}) / (e n)$, electron pressure $\nabla P_e / (e n)$, and resistive diffusion $\eta \mathbf{J}$.

---

### 3.4 3D3V Positivity Limiter & Boris Rotational Splitting
* **6D Zhang–Shu Positivity Limiter:**
  - Evaluates cell-averaged mass $\bar{f} = \frac{1}{64} \sum w_{\alpha} w_{\beta} f$ over 4096 GLL points.
  - Scales distribution around $\bar{f}$ with limiter parameter $\theta = \min(1, (\bar{f} - \epsilon)/(\bar{f} - f_{\min}))$.
  - Strictly preserves $f \ge 0$ while conserving total ion mass to $< 10^{-13}$.
* **3D3V Boris Rotational Operator Splitting:**
  - Decouples magnetic gyration $(\mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f$ using analytical 3D Rodrigues rotation.
  - Evaluates degree-3 Lagrange interpolation on the 3D velocity GLL cube.
  - Unconditionally stable for large time steps ($5\times\text{--}10\times \Delta t_{\text{CFL}}$).

---

## 4. Milestone 16: Integrated 3D3V Global Mini-Magnetosphere & Obstacle Science Benchmark

Milestone 16 unifies all components into a grand challenge production benchmark: **3D Global Mini-Magnetosphere Interaction**.

```text
                  Incoming Solar Wind (M_A = 4.0, u_x = -1.0)
     ─────────────────────────────────────────────────────────────────►
                                     ▲
                                   Bow Shock
                                  /         \
                                 /  Magneto- \
                                │    pause    │
                                │   ┌─────┐   │
                       Cusp ──► │   │ (M) │   │ ◄── Trapped Radiation Belts
                                │   └─────┘   │
                                 \   Planet  /
                                  \         /
                                   \       /
                                    ───────
                                  Magnetotail
                                 Reconnection
```

### 4.1 Physical Benchmark Configuration
* **Domain:** $[-15, 15] d_i \times [-10, 10] d_i \times [-10, 10] d_i$.
* **Obstacle:** Planetary body with radius $R_B = 2.0\,d_i$ placed at origin $(0, 0, 0)$.
* **Intrinsic Dipole:** Dipole moment $\mathbf{M} = (0, 0, M_z)$ pointing southward ($M_z = -10.0$).
* **Solar Wind Inflow:** Injected at $+x$ boundary with $n_{\text{sw}} = 1.0$, $u_x = -1.0\,v_A$, $B_z = +1.0$ (northward, driving dayside reconnection) or $B_z = -1.0$ (southward, driving tail reconnection).
* **Outer Boundaries:** Inflow at $+x$, Outflow at $-x$, Periodic in $y$ and $z$.
* **Inner Boundary:** Absorbing surface on $r = R_B$ with superconducting or dielectric core.

### 4.2 Key Science Features Resolved
1. **3D Curved Bow Shock:** Super-Alfvénic deceleration and ion heating with $M_A \approx 4.0$.
2. **Magnetopause Stand-Off Distance:** Empirically matches Chapman–Ferraro balance between solar wind dynamic pressure and dipole magnetic pressure:
   $$R_{\text{mp}} \approx \left( \frac{B_D^2}{2\mu_0 \rho_{\text{sw}} u_{\text{sw}}^2} \right)^{1/6}$$
3. **Polar Cusps:** Direct solar wind entry into high-latitude magnetic funnels.
4. **Nightside Magnetotail & Plasma Sheet:** Current sheet thinning, Hall quadrupole fields, and 3D kinetic reconnection X-lines.
5. **Wake Cavity Formation:** Deep density depletion ($n < 0.05\,n_{\text{sw}}$) behind unmagnetized obstacle bodies.

---

## 5. Phase 5 Milestone Roadmap

| Milestone | Key Deliverables | Primary Verification Target | Success Criteria | Status |
|---|---|---|---|---|
| **Milestone 14**<br/>*Field Splitting & Boundary System* | 1. $\mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$ splitting in Maxwell & Ohm's law<br/>2. Analytic Dipole & Background Field types<br/>3. Unified Inflow/Outflow/Conducting/Periodic outer BCs<br/>4. Immersed Spherical Obstacle with particle absorption/reflection<br/>5. Superconducting vs Dielectric core electrodynamics | - Dipole field preserved to $< 10^{-14}$<br/>- Div B clean without dipole dissipation<br/>- Lunar wake cavity formation ($n_{\text{wake}} < 0.05$)<br/>- Exact particle flux conservation at walls | Zero divergence error on $\mathbf{B}_0$<br/>Zero allocation in BC evaluation | **Complete** |
| **Milestone 15**<br/>*Full 3D3V Phase-Space Architecture* | 1. `PhaseGrid3D3V`, `HybridFields3D`, `PhaseSpacePool3D3V`<br/>2. 3D SBP-SAT spatial derivatives & Dedner GLM cleaning<br/>3. 12-face upwind 6D Vlasov DG kernels<br/>4. 3D3V moment reductions ($n, \mathbf{u}, \mathbb{P}$)<br/>5. 3D3V Zhang-Shu limiter & 3D3V Boris splitting<br/>6. 3D rectilinear `.vtr` ParaView exporter | - 3D oblique Alfvén wave dispersion ($< 1\%$ error)<br/>- 3D solid-body gyration amplitude $> 95\%$<br/>- Strict mass conservation $< 10^{-14}$<br/>- Positivity $f \ge 0$ in 3D shock | Full 6D GPU execution<br/>Zero allocations in time step | **Complete** |
| **Milestone 16**<br/>*Global Mini-Magnetosphere Benchmark* | 1. Coupled 3D3V simulation driver with $\mathbf{B}_0$ and obstacle<br/>2. 3D Mini-Magnetosphere interaction benchmark<br/>3. 3D Curved bow shock & magnetopause standoff<br/>4. Polar cusps and nightside tail reconnection<br/>5. Unmagnetized asteroid/lunar wake benchmark | - Bow shock jump relations match Rankine-Hugoniot<br/>- $R_{\text{mp}}$ scales with $(M^2 / \rho u^2)^{1/6}$<br/>- Energy conservation $< 0.1\%$ drift<br/>- Non-thermal ion crescent VDFs in cusps | Benchmark report & ParaView 3D visualizations | **Complete** |

---

## 6. Implementation Sequence

1. **Step 1 (Milestone 14 - Foundation):**
   - Create `src/FieldSplitting.jl`: Define `AbstractBackgroundField`, `DipoleField`, `UniformBackgroundField`, and evaluate $\mathbf{B}_0(\mathbf{x})$.
   - Update `FieldSolver.jl` and `FieldSolver2D.jl` to evolve $\mathbf{B}_1$ with $\mathbf{B}_0$ coupling.
   - Implement `src/Obstacles.jl`: Define `SphericalObstacle`, surface masking, particle absorption, and conducting/dielectric boundary conditions.
   - Implement comprehensive outer boundary conditions in `src/Boundaries.jl`.
   - Unit tests in `test/test_field_splitting.jl` and `test/test_obstacle_bc.jl`.
2. **Step 2 (Milestone 15 - 3D3V Core):**
   - Implement `src/Grids3D.jl`: `PhaseGrid3D3V`, `HybridFields3D`, `PhaseSpacePool3D3V`.
   - Implement `src/FieldSolver3D.jl`: 3D SBP-SAT spatial differentiation, curl, and GLM divergence cleaning.
   - Implement `src/KernelsVlasov3D.jl`: 12-face 6D DG upwind advection kernels.
   - Implement `src/KernelsMoments3D.jl`: parallel moment reductions over $4^3 = 64$ velocity nodes.
   - Implement 3D3V Zhang-Shu limiter and 3D3V Boris rotational splitting in `src/KernelsLimiter.jl` and `src/CFLAlleviation.jl`.
   - Add 3D VTK export in `src/IO.jl`.
   - Unit tests in `test/test_3d3v.jl`.
3. **Step 3 (Milestone 16 - Benchmark Integration):**
   - Update `Simulation.jl` to support `dim = 3` with obstacle and field splitting options.
   - Create `examples/mini_magnetosphere_3d.jl` and `examples/lunar_wake_3d.jl`.
   - Verification tests in `test/test_mini_magnetosphere.jl`.
   - Update documentation in `docs/src/` with 3D3V formulation, obstacle BCs, and visualization galleries.
   - Build docs and verify Aqua QA.
