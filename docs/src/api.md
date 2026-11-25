# API Reference

This page documents every type, struct and function across `LingXiaoBoltz.jl`. Every exported name
carries a docstring; `docs/check_api_coverage.jl` enforces that, and `docs/check_pages.jl` enforces
that every submodule is listed below.

## Entry points

Start here. These are the symbols a user meets first; everything else is grouped by submodule in
the sections that follow.

```@docs
Simulation
step!
run_simulation!
compute_vlasov_dt
compute_faraday_nsub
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

### Distributed execution

```@docs
DomainPartition2D
create_domain_partition_2d
DomainPartition3D
create_domain_partition_3d
GhostExchange
create_ghost_exchange
pack_ghost_elements!
unpack_ghost_elements!
DistributedHaloExchange
global_reduce
```

Experimental standalone submodules (`LingXiaoBoltz.Curvilinear` and low-level adaptation helpers in
`LingXiaoBoltz.BlockSparse`) are not exported at top level and are documented in
[Submodule reference](#submodule-reference) below.

## Submodule reference

```@autodocs
Modules = [
    LingXiaoBoltz,
    LingXiaoBoltz.Normalization,
    LingXiaoBoltz.BasisGLL,
    LingXiaoBoltz.Grids,
    LingXiaoBoltz.Workspace,
    LingXiaoBoltz.BackendServices,
    LingXiaoBoltz.KernelsVlasov,
    LingXiaoBoltz.KernelsVlasov2D,
    LingXiaoBoltz.KernelsVlasov3D,
    LingXiaoBoltz.FieldSolver,
    LingXiaoBoltz.ElectronClosure,
    LingXiaoBoltz.KernelsLimiter,
    LingXiaoBoltz.KernelsMoments,
    LingXiaoBoltz.Boundaries,
    LingXiaoBoltz.FieldSplitting,
    LingXiaoBoltz.Obstacles,
    LingXiaoBoltz.IonosphereCoupling,
    LingXiaoBoltz.PoissonSolvers,
    LingXiaoBoltz.TimeIntegration,
    LingXiaoBoltz.CFLAlleviation,
    LingXiaoBoltz.IMEX,
    LingXiaoBoltz.Curvilinear,
    LingXiaoBoltz.Diagnostics,
    LingXiaoBoltz.BlockSparse,
    LingXiaoBoltz.IO,
    LingXiaoBoltz.SimulationModule,
    LingXiaoBoltz.DistributedDomain,
    LingXiaoBoltz.Collisions,
    LingXiaoBoltz.NeutralBGK,
    LingXiaoBoltz.IonSources,
    LingXiaoBoltz.MultiSpecies
]
```
