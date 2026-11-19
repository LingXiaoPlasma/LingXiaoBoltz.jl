# LingXiaoDG.jl Documentation

Welcome to the documentation for **`LingXiaoDG.jl`** (**灵鸮 / 凌霄**, *Língxiāo*), a high-order Discontinuous Galerkin (DG) Vlasov/Boltzmann kinetic simulation framework written in pure Julia.

## What is LingXiaoDG.jl?

`LingXiaoDG.jl` bridges fluid magnetohydrodynamics (MHD) and particle-in-cell (PIC) models for space, ionospheric, and astrophysical plasmas. Across planetary magnetospheres, collisionless shocks, magnetic reconnection layers, and collisional E-region instabilities, kinetic ion dynamics and collisional relaxation shape wave excitation, transport, and dissipation alongside fluid electrons.

By evolving the **Eulerian Vlasov–Maxwell, Vlasov–Poisson, and Vlasov–BGK (Boltzmann relaxation)** equations directly on a nodal grid in phase space, `LingXiaoDG.jl` eliminates the statistical sampling noise inherent in PIC methods, providing clean phase-space representations of velocity distribution functions (VDFs), non-thermal beams, and gyrophase-bunched rings.

The name **LingXiao** (*Língxiāo*) carries a dual Chinese meaning: **灵鸮** (nimble owl, renowned for silent flight — reflecting the noise-free nature of Eulerian kinetic solvers) and **凌霄** (soaring into the upper skies — a nod to our interest in space plasma simulations, among broader kinetic plasma applications).

## Core Capabilities

- **Mathematical Engine:** Degree-parameterised nodal Gauss-Lobatto-Legendre (GLL) tensor product elements ($P \in \{2,3,4,5\}$ nodes, default $P = 4$) with Summation-By-Parts (SBP) Simultaneous Approximation Term (SAT) energy stability and diagonal mass matrices.
- **Kinetic Hybrid Physics:** Multi-dimensional 1D3V, 2D3V, and full 3D3V solvers with Generalized Ohm's law (Hall effect, electron pressure, resistivity) and Dedner hyperbolic GLM divergence cleaning.
- **Block-Sparse Velocity Space:** Seeded block-sparse phase-space pooling (`sparse = true`), plus standalone dynamic halo activation/pruning helpers in `LingXiaoDG.BlockSparse` (`exp`).
- **Electron Closures:** Isothermal, adiabatic, `:pe`, double-adiabatic (CGL) and inertial electron closures on `Simulation` / `step!`.
- **Experimental Standalone Extensions (`exp`):** Velocity-space multi-rate LTS & Boris rotational splitting (`LingXiaoDG.CFLAlleviation`), IMEX ARK steppers (`LingXiaoDG.IMEX`), curvilinear metrics & 2D advection (`LingXiaoDG.Curvilinear`), Dougherty/Coulomb collisions (`LingXiaoDG.Collisions`), and multi-species steppers (`LingXiaoDG.MultiSpecies`) — not wired into `Simulation` / `step!`.
- **Distributed Execution:** Ghost-element halo exchange over `MPI.jl` with verified 1/2/4-rank runs and domain-total diagnostics.
- **Accelerated Computing:** High-performance multi-threaded CPU execution and portable GPU kernels via `KernelAbstractions.jl`.

## Current Limitations

- **Fluid-Electron & Non-Relativistic Regime:** `LingXiaoDG.jl` solves hybrid kinetic-ion / fluid-electron Vlasov–Maxwell (Darwin / Generalized Ohm's law, without $\partial_t \mathbf{E}$ displacement current or light waves) and electrostatic Vlasov–Poisson / collisional quasineutral equations. Full relativistic or kinetic-electron Vlasov–Maxwell physics is not modeled, and fixed-neutral BGK collisions (`BGKCollisionOperator`) assume a prescribed background neutral fluid without ionization or chemistry.
- **Cartesian Geometry & Static `step!` Sparsity:** `Simulation` and `step!` operate on uniform Cartesian grids with immersed penalty-masked obstacles (`SphericalObstacle`, infinite-axis `CylindricalObstacle`, `EllipsoidalObstacle`); there is no spatial AMR, and curvilinear mappings (`LingXiaoDG.Curvilinear`) are standalone 2D/3D prototypes unwired from `Simulation` and `FieldSolver`. Block-sparse runs (`sparse = true`) keep a static active-block set during `step!` unless `LingXiaoDG.BlockSparse` halo activation/pruning helpers are called manually between steps.
- **Degree Ceiling & 6D Memory Footprint:** Nodal GLL kernels are instantiated only for `P ∈ {2,3,4,5}`, and decoupled velocity degree (`Pv < P`) is available in 3D3V only. Despite mixed precision, 2-register `:lowstorage_rk2`, block sparsity, and `Pv = 2`, 6D Eulerian phase-space grids remain memory-bound at high spatial and velocity resolutions compared with PIC codes.
- **Standalone Experimental Submodules (`exp`):** Multi-species ion kinetics (`LingXiaoDG.MultiSpecies`), Dougherty/Coulomb collisions (`LingXiaoDG.Collisions`), 1D3V/2D3V IMEX steppers (`LingXiaoDG.IMEX`), and LTS / Boris integrators (`LingXiaoDG.CFLAlleviation`) have separate APIs and are not selectable through `Simulation` / `step!`.
- **GPU & Distributed MPI Constraints:** GPU execution is verified locally on `CUDA.jl` (no GPU CI runner; AMDGPU/Metal/oneAPI are untested), while `:quasineutral` is CPU-only and Coulomb/`NeutralBGK` operators stage device pools through host memory. MPI domain decomposition (`DomainPartition3D`) is 3D3V-only, requires even grid divisibility (`Nx % Px == 0`), stages halo buffers on the host without CUDA-aware MPI, and writes unmerged per-rank VTK files.

See the [Support Matrix](support_matrix.md) (including [§6 Current Limitations](support_matrix.md#6-current-limitations)) for the full capability contract, verification status, and subsystem restrictions.
