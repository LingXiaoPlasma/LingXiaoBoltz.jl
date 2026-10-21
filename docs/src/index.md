# VlasovDG.jl Documentation

Welcome to the documentation for **`VlasovDG.jl`**, a high-order Discontinuous Galerkin (DG) kinetic-ion / fluid-electron hybrid plasma simulation framework written in pure Julia.

## What is VlasovDG.jl?

`VlasovDG.jl` bridges the gap between fluid magnetohydrodynamics (MHD) and fully kinetic Particle-in-Cell (PIC) codes for collisionless space and astrophysical plasmas. In many plasma environments—such as planetary magnetospheres, collisionless shocks, and magnetic reconnection regions—ion kinetics dictate energy dissipation, wave excitation, and magnetic topology changes, while electrons can be accurately modeled as a neutralizing fluid.

By solving the **Eulerian Vlasov equation** directly on a nodal grid in phase space, `VlasovDG.jl` eliminates the statistical sampling noise inherent in PIC methods, providing clean phase-space representations of velocity distribution functions (VDFs), non-thermal beams, and gyrophase-bunched rings.

## Core Capabilities

- **Mathematical Engine:** Degree-parameterised nodal Gauss-Lobatto-Legendre (GLL) tensor product elements ($P \in \{2,3,4,5\}$ nodes, default $P = 4$) with Summation-By-Parts (SBP) Simultaneous Approximation Term (SAT) energy stability and diagonal mass matrices.
- **Kinetic Hybrid Physics:** Multi-dimensional 1D3V, 2D3V, and full 3D3V solvers with Generalized Ohm's law (Hall effect, electron pressure, resistivity) and Dedner hyperbolic GLM divergence cleaning.
- **Adaptive Memory Management:** Dynamic block-sparse phase-space pooling reducing memory requirements by up to 500× for localized distribution functions.
- **Advanced Time Integration:** Velocity-space multi-rate local time-stepping (LTS), exact Boris rotational splitting, and IMEX ARK schemes to alleviate strict gyrofrequency CFL constraints.
- **Electron & Collision Physics:** Isothermal, double-adiabatic (CGL) and inertial electron closures, plus conservative Dougherty and cross-species Coulomb collision operators.
- **Spatial AMR:** Quadtree-based non-conforming mesh refinement with machine-precision conservative 2:1 mortar interface projections.
- **Distributed Execution:** Ghost-element halo exchange over `MPI.jl` with verified 1/2/4-rank runs and domain-total diagnostics.
- **Accelerated Computing:** High-performance multi-threaded CPU execution and portable GPU kernels via `KernelAbstractions.jl`.

See the [Support Matrix](support_matrix.md) for what is verified, what is experimental, and what is not implemented.
