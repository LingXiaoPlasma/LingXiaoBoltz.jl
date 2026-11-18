# LingXiaoDG.jl Documentation

Welcome to the documentation for **`LingXiaoDG.jl`** (**灵鸮 / 凌霄**, *Língxiāo* — agile owl soaring through the upper atmosphere), a high-order Discontinuous Galerkin (DG) Vlasov/Boltzmann kinetic simulation framework written in pure Julia.

## What is LingXiaoDG.jl?

`LingXiaoDG.jl` bridges fluid magnetohydrodynamics (MHD) and particle-in-cell (PIC) models for space, ionospheric, and astrophysical plasmas. Across planetary magnetospheres, collisionless shocks, magnetic reconnection layers, and collisional E-region instabilities, kinetic ion dynamics and collisional relaxation shape wave excitation, transport, and dissipation alongside fluid electrons.

By evolving the **Eulerian Vlasov–Maxwell, Vlasov–Poisson, and Vlasov–BGK (Boltzmann relaxation)** equations directly on a nodal grid in phase space, `LingXiaoDG.jl` eliminates the statistical sampling noise inherent in PIC methods, providing clean phase-space representations of velocity distribution functions (VDFs), non-thermal beams, and gyrophase-bunched rings.

## Core Capabilities

- **Mathematical Engine:** Degree-parameterised nodal Gauss-Lobatto-Legendre (GLL) tensor product elements ($P \in \{2,3,4,5\}$ nodes, default $P = 4$) with Summation-By-Parts (SBP) Simultaneous Approximation Term (SAT) energy stability and diagonal mass matrices.
- **Kinetic Hybrid Physics:** Multi-dimensional 1D3V, 2D3V, and full 3D3V solvers with Generalized Ohm's law (Hall effect, electron pressure, resistivity) and Dedner hyperbolic GLM divergence cleaning.
- **Block-Sparse Velocity Space:** Seeded block-sparse phase-space pooling (`sparse = true`), plus standalone dynamic halo activation/pruning helpers in `LingXiaoDG.BlockSparse` (`exp`).
- **Electron Closures:** Isothermal, adiabatic, `:pe`, double-adiabatic (CGL) and inertial electron closures on `Simulation` / `step!`.
- **Experimental Standalone Extensions (`exp`):** Velocity-space multi-rate LTS & Boris rotational splitting (`LingXiaoDG.CFLAlleviation`), IMEX ARK steppers (`LingXiaoDG.IMEX`), curvilinear metrics & 2D advection (`LingXiaoDG.Curvilinear`), Dougherty/Coulomb collisions (`LingXiaoDG.Collisions`), and multi-species steppers (`LingXiaoDG.MultiSpecies`) — not wired into `Simulation` / `step!`.
- **Distributed Execution:** Ghost-element halo exchange over `MPI.jl` with verified 1/2/4-rank runs and domain-total diagnostics.
- **Accelerated Computing:** High-performance multi-threaded CPU execution and portable GPU kernels via `KernelAbstractions.jl`.

See the [Support Matrix](support_matrix.md) for what is verified, what is experimental, and what is not implemented.
