# VlasovDG.jl

*High-order Discontinuous Galerkin (DG) kinetic-ion / fluid-electron hybrid plasma simulation in pure Julia.*

[![CI](https://github.com/henry2004y/VlasovDG.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/henry2004y/VlasovDG.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-vitepress-blue.svg)](https://henry2004y.github.io/VlasovDG.jl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

---

## Overview

`VlasovDG.jl` is a production-grade, high-order Discontinuous Galerkin Eulerian plasma solver for collisionless space and astrophysical plasmas. By treating ions kinetically through the Vlasov equation and electrons as a massless neutralizing fluid governed by Generalized Ohm's Law and Faraday's Law, `VlasovDG.jl` captures ion-scale kinetic dynamics without the numerical particle noise typical of Particle-in-Cell (PIC) codes.

```mermaid
flowchart TB
    subgraph SETUP["1 · Set up a problem"]
        GRID["Phase-space grid<br/>1D3V · 2D3V · 3D3V"]
        BASIS["Nodal DG basis<br/>degree P = 2…5"]
        SPEC["Ion species<br/>single or multi"]
        BC["Boundaries & bodies<br/>inflow · outflow · obstacles"]
        GRID ~~~ BASIS ~~~ SPEC ~~~ BC
    end

    subgraph STEP["2 · Time step"]
        VLASOV["Kinetic ions<br/>Vlasov equation"]
        MOM["Moments<br/>density · velocity"]
        OHM["Fluid electrons<br/>Ohm's law"]
        FARADAY["Magnetic field<br/>Faraday's law"]
        VLASOV --> MOM --> OHM --> FARADAY --> VLASOV
    end

    subgraph OPTIONS["Physics options"]
        STEPPERS["Time steppers<br/>RK · IMEX · LTS · Boris"]
        CLOSURE["Electron closures<br/>isothermal · CGL · inertial"]
        COLL["Collisions<br/>Dougherty · Coulomb"]
        STEPPERS ~~~ CLOSURE ~~~ COLL
    end

    subgraph BACKENDS["Hardware"]
        CPU["CPU<br/>threaded"]
        GPU["GPU<br/>CUDA"]
        MPI["Cluster<br/>MPI"]
        CPU ~~~ GPU ~~~ MPI
    end

    subgraph OUT["3 · Analyse"]
        DIAG["Diagnostics<br/>conservation · VDFs"]
        IO["Output<br/>JLD2 · ParaView VTK"]
        CB["Callbacks<br/>custom hooks"]
        DIAG ~~~ IO ~~~ CB
    end

    SETUP --> STEP
    OPTIONS -.-> STEP
    BACKENDS -.-> STEP
    STEP --> OUT
    SETUP ~~~ OPTIONS
    OPTIONS ~~~ BACKENDS
```

---

## Key Features

- **Degree-Parameterised Nodal GLL Discretization:**
  Collocated quadrature with $P \in \{2,3,4,5\}$ nodes per dimension (default $P = 4$, degree $p = 3$) gives an exact diagonal mass matrix satisfying the Summation-By-Parts (SBP) property, ensuring strict energy stability and free-stream preservation to $< 10^{-14}$. $P$ is a compile-time parameter: kernels, limiters, diagnostics and I/O all follow the basis.
- **Kinetic Hybrid Model:**
  Vlasov ions coupled to a fluid electron response with Hall drift, electron pressure gradient $\nabla P_e$, and anomalous resistivity $\eta \mathbf{J}$.
- **Electron Closures & Collisions:**
  Scalar isothermal $P_e$, double-adiabatic (CGL) tensor $\mathbf{P}_e$ with $P_{e\parallel}/P_{e\perp}$, optional electron inertia, plus conservative Dougherty and cross-species Coulomb collision operators with a Strang-split coupling.
- **Complete 3D Boundaries & Multi-Species:**
  All six 3D faces accept periodic / inflow / outflow / conducting-wall conditions with ghost distributions, and multi-species states run in 1D3V, 2D3V and 3D3V with the mass-weighted bulk velocity kept distinct from the charge-weighted current velocity.
- **Distributed MPI Execution:**
  Ghost-element halo exchange (the neighbour's interior trace, not an averaged face) with `DomainPartition3D`, verified at 1, 2 and 4 ranks; the serial path is bitwise unchanged.
- **Dedner Hyperbolic GLM Divergence Cleaning:**
  Augmented Maxwell system dynamically damps and propagates numerical magnetic monopoles ($\nabla \cdot \mathbf{B} = 0$) out of the computational domain.
- **Dynamic Block-Sparse Velocity Space:**
  Dynamically activates and prunes 3D velocity blocks, reducing global phase-space memory by $>500\times$ for beam and ring distributions.
- **Advanced CFL Alleviation:**
  - **Velocity Multi-Rate LTS:** Advances the high-velocity tail shell at `dt/2` and the thermal core at `dt`, second order including the shell interface.
  - **Boris Rotational Splitting:** Decouples magnetic gyration via exact Rodrigues rotations across GLL nodes, remaining unconditionally stable at $5\times\text{--}10\times \Delta t_{\text{CFL}}$.
- **Spatial AMR & Mortar Projections:**
  Hierarchical 2D quadtree grids with 2:1 non-conforming mortar projection matrices ($P, R$) preserving numerical fluxes to machine precision ($< 10^{-14}$).
- **Grid-Size-Independent Allocation Hot Path:**
  A `StepWorkspace` owned by `Simulation` carries every field-sized temporary, so one `step!` allocates a grid-independent residual (~10 kB on CPU, from the `KernelAbstractions` launch path) instead of the ~820 KiB it used to allocate per step.
- **Modern Workflow & Visualization:**
  Native JLD2 bitwise checkpointing and ParaView-ready rectilinear `.vtr` file exports for both 2D macroscopic fields and 3D velocity distribution functions (VDFs).

---

## Installation

Install `VlasovDG.jl` using the Julia package manager:

```julia
using Pkg
Pkg.add(url="https://github.com/henry2004y/VlasovDG.jl.git")
```

To run on a GPU, load your vendor package and pass its backend (`CUDA.CUDABackend()`, etc.). Kernels are written portably with `KernelAbstractions.jl`; only the CPU backend is covered by CI, and a package extension exists for CUDA alone. See the [support matrix](https://henry2004y.github.io/VlasovDG.jl/dev/support_matrix/) for the current status of each backend.

---

## Quickstart

### 1D3V Circularly Polarized Alfvén Wave

```julia
using VlasovDG

# Create a 1D3V simulation on CPU (or CUDA.CUDABackend() on GPU)
sim = Simulation(
    CPU();
    dim = 1,
    Nx = 16,
    x_bounds = (0.0, 10.0),
    Nv = (8, 8, 8),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    cfl = 0.4
)

# Initialize uniform Maxwellian distribution with an Alfvén perturbation
init_alfven_wave!(sim; B0 = 1.0, dB = 0.1, n0 = 1.0)

# Evolve for 100 steps
for step in 1:100
    step!(sim)
end

# Save snapshot to ParaView VTK
write_vtk_fields(sim, "alfven_100")
```

### 2D3V GEM Magnetic Reconnection

```julia
using VlasovDG

# Initialize 2D3V GEM Challenge configuration
sim = Simulation(
    CPU();
    dim = 2,
    Nx = 32, Ny = 16,
    x_bounds = (-12.8, 12.8),
    y_bounds = (-6.4, 6.4),
    Nv = (8, 8, 8),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    cfl = 0.3
)

# Set Harris sheet equilibrium with quadrupole Hall perturbation
# ... run time stepping with subcycled Faraday-GLM ...
```

See `examples/` for complete runnable benchmark scripts. Every script runs in "smoke mode" with
`VLASOVDG_EXAMPLE_STEPS=2`, which is how CI exercises them.

---

## Documentation map

| Page | What it answers |
| :--- | :--- |
| [Getting Started](https://henry2004y.github.io/VlasovDG.jl/dev/getting_started/) | How do I install and run my first simulation? |
| [Support Matrix](https://henry2004y.github.io/VlasovDG.jl/dev/support_matrix/) | What is supported, tested, experimental, or not implemented? |
| [Degree and Basis](https://henry2004y.github.io/VlasovDG.jl/dev/degree_and_basis/) | Which `P` should I use, and what does it cost? |
| [Electron Closures & Collisions](https://henry2004y.github.io/VlasovDG.jl/dev/electron_and_collisions/) | Isothermal vs CGL vs inertial electrons; Dougherty vs Coulomb collisions |
| [Mathematical Formulation](https://henry2004y.github.io/VlasovDG.jl/dev/mathematical_formulation/) | What equations are being solved, and how are they discretised? |
| [Numerical Verification](https://henry2004y.github.io/VlasovDG.jl/dev/numerical_verification/) | What convergence order is enforced, and where does every number come from? |
| [Multi-Species Plasmas](https://henry2004y.github.io/VlasovDG.jl/dev/multispecies/) | How do I run H⁺/O⁺ mixtures, and which bulk velocity goes where? |
| [3D Space Physics & Obstacles](https://henry2004y.github.io/VlasovDG.jl/dev/space_physics_obstacles/) | Field splitting, immersed obstacles, six-face boundary conditions |
| [Distributed MPI](https://henry2004y.github.io/VlasovDG.jl/dev/distributed_mpi/) | How do I decompose the domain and launch with `mpiexec`? |
| [CFL Alleviation](https://henry2004y.github.io/VlasovDG.jl/dev/cfl_alleviation/) | Which time-integration trick removes which restriction? |
| [Curvilinear & IMEX](https://henry2004y.github.io/VlasovDG.jl/dev/curvilinear_imex/) | Body-fitted geometry and implicit-explicit stepping |
| [Spatial AMR & Scaling](https://henry2004y.github.io/VlasovDG.jl/dev/spatial_amr_scaling/) | Quadtree refinement, mortars, halo exchange |
| [Visualization & I/O](https://henry2004y.github.io/VlasovDG.jl/dev/visualization/) | Checkpoints, VTK export, CairoMakie plotting |
| [Physical Validations](https://henry2004y.github.io/VlasovDG.jl/dev/physical_validations/) | Which physics benchmarks pass, with which tolerances? |
| [Performance](https://henry2004y.github.io/VlasovDG.jl/dev/performance/) | Throughput, allocation floor, MPI scaling |
| [API Reference](https://henry2004y.github.io/VlasovDG.jl/dev/api/) | Every exported symbol |

---

## Verification & Benchmarks

`VlasovDG.jl` is extensively tested with 650+ unit and physical verification tests across 49 testsets. Every row below is re-measured by the named test on each CI run:

| Benchmark | Target Physics | Verification Criterion | Status | Test |
|---|---|---|---|---|
| **Alfvén Wave** | Magnetosonic & shear propagation | Wave rotation & phase preservation | Passed | `test_alfven_wave.jl` |
| **Solid-Body Gyration** | Single-particle Lorentz acceleration | $>95\%$ peak amplitude retention over full $\tau_{ci}$ | Passed | `test_gyration.jl` |
| **Hybrid Shock Tube** | Riemann problem & contact discontinuities | Open boundary buffer stability | Passed | `test_shock_tube.jl` |
| **PlasmaBO.jl Parity** | Linear kinetic dispersion relation | $<3\%$ frequency & damping rate error | Passed | `test_plasmabo_dispersion.jl` |
| **GEM Reconnection** | Ion diffusion region & Hall quadrupole | $E_R \approx 0.1$, $B_z$ quadrupolar symmetry | Passed | `test_gem_reconnection.jl` |
| **2D Bow Shock** | Collisionless shock reflection & rippling | Gyro-phase bunched crescent VDFs | Passed | `test_bow_shock.jl` |
| **2:1 Mortar Interfaces** | Non-conforming AMR flux projection | Machine-precision conservation ($< 10^{-14}$) | Passed | `test_coupled_amr.jl` |
| **Degree-Parametric Basis** | SBP identity & monomial exactness | Residual $\le 10\,\epsilon_{\text{mach}}$ for $P = 2\ldots6$ | Passed | `test_basis_degree.jl` |
| **h/p Convergence** | Observed order of accuracy | Advection & Poisson slopes $\ge p - 0.2$ | Passed | `test_convergence.jl` |
| **Reference Fingerprints** | Refactor safety net | $P = 4$ sums reproduced at `rtol = 1e-14` | Passed | `reference_fingerprints.jl` |
| **Allocation Floor** | Hot-path allocation | Grid-independent, $\le 32$ kB per `step!` | Passed | `test_alloc_scaling.jl` |
| **CGL Electron Closure** | Mirror force identity | 0.084 % error at $N = 32$ | Passed | `test_electron_closure.jl` |
| **Coulomb Collisions** | Conservation & $H$-theorem | Drift $\le 10^{-13}$; equipartition within 5 % | Passed | `test_coulomb_collisions.jl` |
| **3D Domain Boundaries** | Six faces × four conditions | Wall shielding $\ge 99\%$, inflow moments to $10^{-12}$ | Passed | `test_3d_boundaries.jl` |
| **Multi-Species 3D3V** | Mass- vs charge-weighted velocity | $\ge 2\times$ separation for $\mathrm{H^+}/\mathrm{O^+}$ | Passed | `test_multispecies_3d.jl` |
| **MPI Ghost Exchange** | 2- and 4-rank vs serial | $L^\infty$ agreement $\le 10^{-12}$ | Passed | `test_mpi_ghost.jl` |
| **Curvilinear GCL** | Discrete metric identity | Residual $\le 10^{-12}$ at $P = 3,4,5$ | Passed | `test_curvilinear_degree.jl` |
---

## License

`VlasovDG.jl` is licensed under the [MIT License](LICENSE).
