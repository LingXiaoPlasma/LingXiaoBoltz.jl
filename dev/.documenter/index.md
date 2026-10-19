---
---

# VlasovDG.jl Documentation {#VlasovDG.jl-Documentation}

Welcome to the documentation for **`VlasovDG.jl`**, a high-order Discontinuous Galerkin (DG) kinetic-ion / fluid-electron hybrid plasma simulation framework written in pure Julia.

## What is VlasovDG.jl? {#What-is-VlasovDG.jl?}

`VlasovDG.jl` bridges the gap between fluid magnetohydrodynamics (MHD) and fully kinetic Particle-in-Cell (PIC) codes for collisionless space and astrophysical plasmas. In many plasma environments—such as planetary magnetospheres, collisionless shocks, and magnetic reconnection regions—ion kinetics dictate energy dissipation, wave excitation, and magnetic topology changes, while electrons can be accurately modeled as a neutralizing fluid.

By solving the **Eulerian Vlasov equation** directly on a nodal grid in phase space, `VlasovDG.jl` eliminates the statistical sampling noise inherent in PIC methods, providing clean phase-space representations of velocity distribution functions (VDFs), non-thermal beams, and gyrophase-bunched rings.

```mermaid
mindmap
  root((VlasovDG.jl Architecture))
    Mathematical Engine
      Degree p=3 Nodal GLL Tensor Product
      Strict SBP-SAT Energy Stability
      Diagonal Mass Matrices
      Free-Stream Preservation to Machine Precision
    Kinetic Hybrid Physics
      1D3V and 2D3V Multi-Dimensional Solvers
      Generalized Ohm's Law (Hall, Pe, eta)
      Dedner Hyperbolic GLM Divergence Cleaning
      Subcycled Dispersive Whistler Stepping
    High Performance
      Dynamic Block-Sparse Phase Space (>500x memory saving)
      2-Register Low-Storage Integrator (33.3% memory reduction)
      Zero-Allocation GPU Kernels (CUDA, ROCm, Metal, oneAPI)
    Advanced Algorithms
      Velocity-Space Multi-Rate LTS (3x-5x acceleration)
      Boris Rotational Operator Splitting (5x-10x super-CFL)
      Quadtree Spatial AMR with 2:1 Mortar Projections
      Distributed Halo Packing for GPU-Direct RDMA
```


## Documentation Roadmap {#Documentation-Roadmap}
- **[Getting Started](getting_started.md):** Installation, basic configurations, and running your first simulation.
    
- **[Mathematical Formulation](mathematical_formulation.md):** Deep dive into the nodal GLL basis, Summation-By-Parts operators, Ohm's law, and GLM divergence cleaning.
    
- **[Interactive Tutorials & Demos](demos/velocity_rotation.md):** Step-by-step runnable tutorials covering velocity space gyration, Alfvén wave propagation, collisionless shock tubes, and supersonic flow past obstacles.
    
- **[CFL Alleviation & Steppers](cfl_alleviation.md):** How Velocity Multi-Rate LTS and Boris rotational splitting conquer gyrofrequency constraints.
    
- **[Spatial AMR & Scaling](spatial_amr_scaling.md):** Hierarchical quadtrees, machine-precision 2:1 mortar projections, and distributed domain decomposition.
    
- **[Visualization & I/O](visualization.md):** Checkpoint restart pipelines with JLD2, ParaView export with WriteVTK, and pure-Julia plotting with ReadVTK and CairoMakie.
    
- **[Physical Validations](physical_validations.md):** GEM magnetic reconnection, collisionless bow shock rippling, and analytical dispersion comparisons with PlasmaBO.jl.
    
- **[Computational Performance](performance.md):** BenchmarkTools & AirspeedVelocity profiling suites, memory footprint reductions, and continuous integration tracking.
    
- **[API Reference](api.md):** Complete exported types and functions index.
    
