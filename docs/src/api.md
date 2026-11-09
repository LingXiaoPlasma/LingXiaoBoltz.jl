# API Reference

This page documents every type, struct and function across `VlasovDG.jl`. All 295 exported names
carry a docstring; `docs/check_api_coverage.jl` enforces that, and `docs/check_pages.jl` enforces
that every submodule is listed below.

## Entry points

Start here. These are the symbols a user meets first; everything else is grouped by submodule in
the sections that follow.

```@docs
Simulation
step!
run_simulation!
compute_vlasov_dt
step_adaptive!
```

### Basis and degree

```@docs
GLLBasis
GLLBasis4
gll_basis
gll_basis4
```

### Grids, state and workspace

```@docs
create_dense_grid_1d3v
create_dense_grid_2d3v
create_dense_grid_3d3v
StepWorkspace
create_step_workspace
```

### Boundaries, obstacles and background fields

```@docs
AbstractBoundaryCondition
PeriodicBoundary
InflowBoundary
OutflowBoundary
ConductingWallBoundary
DomainBoundaries2D
DomainBoundaries3D
AbstractObstacle
SphericalObstacle
CylindricalObstacle
EllipsoidalObstacle
```

### Collisions

```@docs
DoughertyCollisionOperator
CoulombCollisionOperator
CoulombWorkspace
create_coulomb_workspace
compute_coulomb_collisions!
strang_coulomb_step_1d!
```

### Multi-species

```@docs
IonSpecies
Proton
Alpha
Oxygen
MultiSpeciesState3D
compute_multispecies_moments_3d!
step_multispecies_3d!
```

### Distributed execution

```@docs
DomainPartition3D
create_domain_partition_3d
GhostExchange
create_ghost_exchange
pack_ghost_elements!
unpack_ghost_elements!
DistributedHaloExchange
global_reduce
```

## Submodule reference

```@autodocs
Modules = [
    VlasovDG,
    VlasovDG.Normalization,
    VlasovDG.BasisGLL,
    VlasovDG.Grids,
    VlasovDG.Grids2D,
    VlasovDG.Grids3D,
    VlasovDG.Workspace,
    VlasovDG.BackendServices,
    VlasovDG.KernelsVlasov,
    VlasovDG.KernelsVlasov2D,
    VlasovDG.KernelsVlasov3D,
    VlasovDG.FieldSolver,
    VlasovDG.FieldSolver2D,
    VlasovDG.FieldSolver3D,
    VlasovDG.ElectronClosure,
    VlasovDG.KernelsLimiter,
    VlasovDG.KernelsMoments,
    VlasovDG.KernelsMoments2D,
    VlasovDG.KernelsMoments3D,
    VlasovDG.Boundaries,
    VlasovDG.FieldSplitting,
    VlasovDG.Obstacles,
    VlasovDG.PoissonSolvers,
    VlasovDG.TimeIntegration,
    VlasovDG.CFLAlleviation,
    VlasovDG.IMEX,
    VlasovDG.Curvilinear,
    VlasovDG.Diagnostics,
    VlasovDG.BlockSparse,
    VlasovDG.IO,
    VlasovDG.SimulationModule,
    VlasovDG.AdaptiveTimeStepping,
    VlasovDG.SpatialAMR,
    VlasovDG.DistributedDomain,
    VlasovDG.Collisions,
    VlasovDG.MultiSpecies,
    VlasovDG.SciMLInterface,
    VlasovDG.TrixiFieldBridge,
    VlasovDG.TrixiMeshAdapter
]
```
