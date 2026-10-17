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
mindmap
  root((VlasovDG.jl))
    Mathematical Core
      Nodal GLL Tensor Product (p=3)
      Strict SBP-SAT Energy Stability
      Collocated Diagonal Mass Matrix
      Machine-Precision Free-Stream Preservation
    Physical Solvers
      1D3V & 2D3V Vlasov-Maxwell Hybrid
      Generalized Ohm's Law (Hall, Pe, eta)
      Dedner Hyperbolic GLM Divergence Cleaning
      Subcycled Dispersive Whistler Stepping
    Performance & HPC
      Dynamic Block-Sparse Phase Space (>500x memory compression)
      2-Register Low-Storage Integrator (33.3% memory reduction)
      Cross-Platform GPU Support (CUDA, ROCm, Metal, oneAPI)
      Zero-Allocation Kernel Execution
    CFL Alleviation & Scaling
      Velocity-Space Multi-Rate LTS (3x-5x speedup)
      Exact Boris Rotational Operator Splitting (5x-10x super-CFL)
      Quadtree Spatial AMR with 2:1 Mortar Projections
      Distributed Domain Decomposition with Contiguous Halo Buffers
```

---

## Key Features

- **Nodal Gauss-Lobatto-Legendre (GLL) Discretization:**
  Collocated quadrature at degree $p=3$ gives an exact diagonal mass matrix satisfying the Summation-By-Parts (SBP) property, ensuring strict energy stability and free-stream preservation to $< 10^{-14}$.
- **Kinetic Hybrid Model:**
  Vlasov ions coupled to a fluid electron response with Hall drift, electron pressure gradient $\nabla P_e$, and anomalous resistivity $\eta \mathbf{J}$.
- **Dedner Hyperbolic GLM Divergence Cleaning:**
  Augmented Maxwell system dynamically damps and propagates numerical magnetic monopoles ($\nabla \cdot \mathbf{B} = 0$) out of the computational domain.
- **Dynamic Block-Sparse Velocity Space:**
  Dynamically activates and prunes 3D velocity blocks, reducing global phase-space memory by $>500\times$ for beam and ring distributions.
- **Advanced CFL Alleviation:**
  - **Velocity Multi-Rate LTS:** Subcycles high-velocity tails across concentric shells while evolving thermal core blocks at macro time steps.
  - **Boris Rotational Splitting:** Decouples magnetic gyration via exact Rodrigues rotations across GLL nodes, remaining unconditionally stable at $5\times\text{--}10\times \Delta t_{\text{CFL}}$.
- **Spatial AMR & Mortar Projections:**
  Hierarchical 2D quadtree grids with 2:1 non-conforming mortar projection matrices ($P, R$) preserving numerical fluxes to machine precision ($< 10^{-14}$).
- **Modern Workflow & Visualization:**
  Native JLD2 bitwise checkpointing and ParaView-ready rectilinear `.vtr` file exports for both 2D macroscopic fields and 3D velocity distribution functions (VDFs).

---

## Installation

Install `VlasovDG.jl` using the Julia package manager:

```julia
using Pkg
Pkg.add(url="https://github.com/henry2004y/VlasovDG.jl.git")
```

To run on GPUs, load your vendor package (`CUDA.jl`, `AMDGPU.jl`, `Metal.jl`, or `oneAPI.jl`), and `VlasovDG.jl` automatically initializes optimized device kernels.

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

See [examples/](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/examples) for complete runnable production benchmark scripts.

---

## Verification & Benchmarks

`VlasovDG.jl` is extensively tested with 650+ unit and physical verification tests:

| Benchmark | Target Physics | Verification Criterion | Status |
|---|---|---|---|
| **Alfvén Wave** | Magnetosonic & shear propagation | Wave rotation & phase preservation | Passed |
| **Solid-Body Gyration** | Single-particle Lorentz acceleration | $>95\%$ peak amplitude retention over full $\tau_{ci}$ | Passed |
| **Hybrid Shock Tube** | Riemann problem & contact discontinuities | Open boundary buffer stability | Passed |
| **PlasmaBO.jl Parity** | Linear kinetic dispersion relation | $<3\%$ frequency & damping rate error | Passed |
| **GEM Reconnection** | Ion diffusion region & Hall quadrupole | $E_R \approx 0.1$, $B_z$ quadrupolar symmetry | Passed |
| **2D Bow Shock** | Collisionless shock reflection & rippling | Gyro-phase bunched crescent VDFs | Passed |
| **2:1 Mortar Interfaces** | Non-conforming AMR flux projection | Machine-precision conservation ($< 10^{-14}$) | Passed |

---

## Documentation

Full interactive documentation built with **[DocumenterVitepress.jl](https://github.com/LuxDL/DocumenterVitepress.jl)** is available at:
**[https://henry2004y.github.io/VlasovDG.jl/](https://henry2004y.github.io/VlasovDG.jl/)**

---

## License & Authors

`VlasovDG.jl` is licensed under the [MIT License](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/LICENSE).  
Maintained by **Hongyang Zhou** (`hyzhou@umich.edu`) and contributors.
