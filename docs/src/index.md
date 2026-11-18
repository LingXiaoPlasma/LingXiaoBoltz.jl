# VlasovDG.jl Documentation

Welcome to the documentation for **`VlasovDG.jl`**, a high-order Discontinuous Galerkin (DG) kinetic-ion / fluid-electron hybrid plasma simulation framework written in pure Julia.

## What is VlasovDG.jl?

`VlasovDG.jl` bridges the gap between fluid magnetohydrodynamics (MHD) and fully kinetic Particle-in-Cell (PIC) codes for collisionless space and astrophysical plasmas. In many plasma environments—such as planetary magnetospheres, collisionless shocks, and magnetic reconnection regions—ion kinetics dictate energy dissipation, wave excitation, and magnetic topology changes, while electrons can be accurately modeled as a neutralizing fluid.

By solving the **Eulerian Vlasov equation** directly on a nodal grid in phase space, `VlasovDG.jl` eliminates the statistical sampling noise inherent in PIC methods, providing clean phase-space representations of velocity distribution functions (VDFs), non-thermal beams, and gyrophase-bunched rings.

## Core Capabilities

- **Mathematical Engine:** Degree-parameterised nodal Gauss-Lobatto-Legendre (GLL) tensor product elements ($P \in \{2,3,4,5\}$ nodes, default $P = 4$) with Summation-By-Parts (SBP) Simultaneous Approximation Term (SAT) energy stability and diagonal mass matrices.
- **Kinetic Hybrid Physics:** Multi-dimensional 1D3V, 2D3V, and full 3D3V solvers with Generalized Ohm's law (Hall effect, electron pressure, resistivity) and Dedner hyperbolic GLM divergence cleaning.
- **Block-Sparse Velocity Space:** Seeded block-sparse phase-space pooling (`sparse = true`), plus standalone dynamic halo activation/pruning helpers in `VlasovDG.BlockSparse` (`exp`).
- **Electron Closures:** Isothermal, adiabatic, `:pe`, double-adiabatic (CGL) and inertial electron closures on `Simulation` / `step!`.
- **Experimental Standalone Extensions (`exp`):** Velocity-space multi-rate LTS & Boris rotational splitting (`VlasovDG.CFLAlleviation`), IMEX ARK steppers (`VlasovDG.IMEX`), curvilinear metrics & 2D advection (`VlasovDG.Curvilinear`), Dougherty/Coulomb collisions (`VlasovDG.Collisions`), and multi-species steppers (`VlasovDG.MultiSpecies`) — not wired into `Simulation` / `step!`.
- **Distributed Execution:** Ghost-element halo exchange over `MPI.jl` with verified 1/2/4-rank runs and domain-total diagnostics.
- **Accelerated Computing:** High-performance multi-threaded CPU execution and portable GPU kernels via `KernelAbstractions.jl`.

See the [Support Matrix](support_matrix.md) for what is verified, what is experimental, and what is not implemented.
