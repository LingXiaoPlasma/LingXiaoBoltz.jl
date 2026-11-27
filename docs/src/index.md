# LingXiaoBoltz.jl Documentation

Welcome to the documentation for **`LingXiaoBoltz.jl`** (**灵鸮 / 凌霄**, *Língxiāo*), a high-order Discontinuous Galerkin (DG) Vlasov/Boltzmann kinetic simulation framework written in pure Julia.

## What is LingXiaoBoltz.jl?

`LingXiaoBoltz.jl` bridges fluid magnetohydrodynamics (MHD) and particle-in-cell (PIC) models for space, ionospheric, and astrophysical plasmas. Across planetary magnetospheres, collisionless shocks, magnetic reconnection layers, and collisional E-region instabilities, kinetic ion dynamics and collisional relaxation shape wave excitation, transport, and dissipation alongside fluid electrons.

By evolving the **Eulerian Vlasov–Maxwell, Vlasov–Poisson, and Vlasov–BGK (Boltzmann relaxation)** equations directly on a nodal grid in phase space, `LingXiaoBoltz.jl` eliminates the statistical sampling noise inherent in PIC methods, providing clean phase-space representations of velocity distribution functions (VDFs), non-thermal beams, and gyrophase-bunched rings.

The name **LingXiao** (*Língxiāo*) carries a dual Chinese meaning: **灵鸮** (nimble owl, renowned for silent flight — reflecting the noise-free nature of Eulerian kinetic solvers) and **凌霄** (soaring into the upper skies — a nod to our interest in space plasma simulations, among broader kinetic plasma applications).

## Core Capabilities

- **Mathematical Engine:** Degree-parameterised nodal Gauss-Lobatto-Legendre (GLL) tensor product elements ($P \in \{2,3,4,5\}$ nodes, default $P = 4$) with Summation-By-Parts (SBP) Simultaneous Approximation Term (SAT) energy stability, diagonal mass matrices, and decoupled velocity degree `(Px, Pv)` in 2D3V and 3D3V.
- **Kinetic Hybrid & Multi-Species Physics:** Single- and multi-species 1D3V, 2D3V, and 3D3V solvers with Generalized Ohm's law (Hall effect, electron pressure, resistivity), Dedner hyperbolic GLM divergence cleaning, explicit or matrix-free implicit midpoint Hall–Faraday stepping, fixed-neutral BGK / Dougherty / Coulomb collisions, and photoionization & charge-exchange sources (`IonNeutralSource`).
- **Block-Sparse Velocity Space:** Seeded block-sparse phase-space pooling (`sparse = true`) with optional automatic halo activation and pruning (`adapt_sparse = true`) wired into `Simulation` / `step!`.
- **Electron Closures:** Isothermal, adiabatic, dynamic `:pe`, double-adiabatic `:cgl` (with optional firehose/mirror isotropization), and 1D/2D/3D `:inertial` electron closures on `Simulation` / `step!`.
- **Steppers & CFL Alleviation:** SSP-RK3, low-storage RK2, electrostatic `:poisson_rk2` / `:quasineutral`, plus wired IMEX (`:imex_ark2` in 1D/2D), multi-rate LTS (`:lts` in 1D/2D), and Boris–Strang (`:boris_strang` in 1D).
- **Experimental Standalone Extension (`exp`):** Curvilinear 2D/3D metrics and 2D spatial advection (`LingXiaoBoltz.Curvilinear`, unwired from `Simulation` / `step!`).
- **Distributed Execution:** 2D3V and 3D3V ghost-element halo exchange over `MPI.jl` (`DomainPartition2D` / `DomainPartition3D`) with verified 1/2/4-rank runs, domain-total diagnostics, and parallel `.pvtr` VTK export.
- **Accelerated Computing:** High-performance multi-threaded CPU execution and portable GPU kernels via `KernelAbstractions.jl`.

## Current Limitations

- **Fluid-Electron & Non-Relativistic Regime:** `LingXiaoBoltz.jl` solves hybrid kinetic-ion / fluid-electron Vlasov–Maxwell (Darwin / Generalized Ohm's law, without $\partial_t \mathbf{E}$ displacement current or light waves) and electrostatic Vlasov–Poisson / collisional quasineutral equations. Full relativistic or kinetic-electron Vlasov–Maxwell physics is not modeled, and neutral interactions (`BGKCollisionOperator`, `IonNeutralSource`) use prescribed neutral backgrounds rather than a self-consistent neutral fluid.
- **Cartesian Geometry:** `Simulation` and `step!` operate on uniform Cartesian grids with immersed penalty-masked obstacles (`SphericalObstacle`, infinite-axis `CylindricalObstacle`, `EllipsoidalObstacle`) and 3D magnetosphere–ionosphere coupling (`IonosphereConfig`, `IonosphereCoupler` via `IonosphereElectrodynamics.jl`); there is no spatial AMR, and curvilinear mappings (`LingXiaoBoltz.Curvilinear`) are standalone 2D/3D prototypes unwired from `Simulation` and `FieldSolver`.
- **Degree Ceiling & 6D Memory Footprint:** Nodal GLL kernels are instantiated only for `P ∈ {2,3,4,5}`, and decoupled velocity degree (`Pv < P`) is available in 2D3V and 3D3V. Despite mixed precision, 2-register `:lowstorage_rk2`, block sparsity, and `Pv = 2`, 6D Eulerian phase-space grids remain memory-bound at high spatial and velocity resolutions compared with PIC codes.
- **Stepper & Extension Scope:** `:imex_ark2` and `:lts` are supported in 1D3V/2D3V and `:boris_strang` in 1D3V on dense single-species grids; `LingXiaoBoltz.Curvilinear` remains standalone (`exp`).
- **GPU & Distributed MPI Constraints:** GPU execution is verified locally on `CUDA.jl` (no GPU CI runner; AMDGPU/Metal/oneAPI are untested), while `:quasineutral` and `IonosphereCoupler` are CPU-only and Coulomb/`NeutralBGK` operators stage device pools through host memory. MPI domain decomposition (`DomainPartition2D` / `DomainPartition3D`) requires even grid divisibility (`Nx % Px == 0`, etc.), does not support dynamic `adapt_sparse = true`, and stages halo buffers on the host without CUDA-aware MPI.

See the [Support Matrix](support_matrix.md) (including [§6 Current Limitations](support_matrix.md#6-current-limitations)) for the full capability contract, verification status, and subsystem restrictions.
