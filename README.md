<img align="right" src="docs/src/assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

# LingXiaoBoltz.jl

*High-order Discontinuous Galerkin (DG) Eulerian kinetic Vlasov/Boltzmann plasma solver in pure Julia — 灵鸮 (Língxiāo, silent owl: noise-free) / 凌霄 (soaring into the upper skies).*

[![CI](https://github.com/LingXiaoPlasma/LingXiaoBoltz.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/LingXiaoPlasma/LingXiaoBoltz.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-vitepress-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoBoltz.jl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

---

## Overview

`LingXiaoBoltz.jl` is a high-order Discontinuous Galerkin (DG) Eulerian kinetic solver for space, ionospheric, and astrophysical plasmas. It evolves kinetic ions via the Vlasov and fixed-neutral Boltzmann–BGK equations coupled either to fluid electrons via Generalized Ohm's Law and Faraday's Law (with Pedersen/Hall collisional drag and isothermal, adiabatic, `:pe`, CGL, or inertial closures) or to electrostatic Poisson and periodic E-region quasineutral solvers, capturing fine 6D phase-space structure without the statistical noise of Particle-in-Cell (PIC) methods.

The name **LingXiao** (*Língxiāo*) carries a dual Chinese meaning: **灵鸮** (nimble owl, renowned for silent flight — reflecting the noise-free Eulerian phase-space representation) and **凌霄** (soaring into the upper skies — a nod to our interest in space plasma simulations, among broader kinetic plasma applications).

Full documentation, tutorials, and verification benchmarks are available in the **[online documentation](https://lingxiaoplasma.github.io/LingXiaoBoltz.jl/dev/)**.

---

## Key Features

- **Multi-Dimensional Phase Space:** 1D3V, 2D3V, and 3D3V simulations with selectable polynomial order (`P ∈ {2,3,4,5}`), decoupled velocity degree `(Px, Pv)` in 2D3V/3D3V, positivity-preserving limiters (`:zhang_shu`, `:subcell`, `:moment_preserving`), and block-sparse velocity grids with optional dynamic halo adaptation (`adapt_sparse = true`).
- **Hybrid, Collisional & Electrostatic Physics:** Kinetic Vlasov ions (single- or multi-species) coupled to fluid electrons (Hall term, isothermal, adiabatic, dynamic `:pe`, double-adiabatic `:cgl` with firehose/mirror isotropization, `:inertial` electron inertia, resistivity, and Dedner GLM divergence cleaning), fixed-neutral BGK / Dougherty / cross-species Coulomb collisions, photoionization & charge-exchange sources (`IonNeutralSource`), and electrostatic Poisson / E-region `:quasineutral` solvers.
- **Time Integration & CFL Alleviation:** Explicit SSP-RK3, low-storage 2-register RK2, implicit midpoint Hall–Faraday (`field_solver = :implicit_midpoint`), plus wired IMEX (`:imex_ark2`), local time stepping (`:lts`), and Boris–Strang (`:boris_strang`) steppers.
- **Boundaries, Obstacles & MI Coupling:** Periodic, inflow, outflow, and conducting-wall domain boundaries across 1D–3D, background field splitting, immersed spherical/cylindrical/ellipsoidal obstacles, and 3D magnetosphere–ionosphere coupling (`IonosphereCoupler`).
- **Parallel & GPU Execution:** Multi-threaded CPU execution, GPU acceleration via `KernelAbstractions.jl` and `CUDA.jl`, and 2D/3D distributed-memory domain decomposition via `MPI.jl`.
- **Checkpointing & Visualization:** Portable JLD2 checkpoint/restart, conservation and phase-space slice diagnostics, and ParaView `.vtr` / parallel `.pvtr` export for macroscopic fields and 3D velocity distributions.
- **Experimental Extensions:** Standalone 2D/3D curvilinear metric/GCL and 2D spatial advection prototype in `LingXiaoBoltz.Curvilinear` (see the [Support Matrix](https://lingxiaoplasma.github.io/LingXiaoBoltz.jl/dev/support_matrix/) for validated vs. experimental status).

---

## Installation

Install `LingXiaoBoltz.jl` from GitHub with the Julia package manager:

```julia
using Pkg
Pkg.add(url="https://github.com/LingXiaoPlasma/LingXiaoBoltz.jl.git")
```

Simulations run on multi-threaded CPUs (`CPU()`) out of the box. Load `CUDA` or `MPI` to enable the optional GPU and distributed-memory package extensions; see the [Support Matrix](https://lingxiaoplasma.github.io/LingXiaoBoltz.jl/dev/support_matrix/) for backend details.

---

## Quickstart

```julia
using LingXiaoBoltz, KernelAbstractions

Lx = 2π
sim = Simulation(
    CPU();
    dim = 1,
    Nx = 16,
    Nv = (8, 8, 8),
    x_bounds = (0.0, Lx),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    Bx = 1.0,
    cfl = 0.4,
)

# Initialize a circularly polarized Alfvén wave in a drifting Maxwellian plasma
(; grid, basis, pool, mgr, fields) = sim
dB, vth = 0.1, 0.5
for ix in 1:size(fields.By, 2), ax in eachindex(basis.ξ)
    x = grid.xmin + (ix - 1 + 0.5 * (basis.ξ[ax] + 1)) * grid.dx
    fields.By[ax, ix] = dB * cos(x)
    fields.Bz[ax, ix] = dB * sin(x)
end
for b in 1:mgr.n_active, ax in eachindex(basis.ξ)
    ix, ivx, ivy, ivz = @view pool.block_coords[:, b]
    x = grid.xmin + (ix - 1 + 0.5 * (basis.ξ[ax] + 1)) * grid.dx
    uy, uz = -dB * cos(x), -dB * sin(x)
    for δ in eachindex(basis.ξ), γ in eachindex(basis.ξ), β in eachindex(basis.ξ)
        vx = grid.vmin[1] + (ivx - 1 + 0.5 * (basis.ξ[β] + 1)) * grid.dv[1]
        vy = grid.vmin[2] + (ivy - 1 + 0.5 * (basis.ξ[γ] + 1)) * grid.dv[2]
        vz = grid.vmin[3] + (ivz - 1 + 0.5 * (basis.ξ[δ] + 1)) * grid.dv[3]
        pool.f[β, γ, δ, ax, b] =
            exp(-(vx^2 + (vy - uy)^2 + (vz - uz)^2) / (2 * vth^2)) / (2π * vth^2)^1.5
    end
end

# Advance for 20 CFL-limited steps and export fields for ParaView
for _ in 1:20
    step!(sim)
end
write_vtk_fields("alfven_wave", sim)
```

See [`examples/`](examples/) and the [Getting Started guide](https://lingxiaoplasma.github.io/LingXiaoBoltz.jl/dev/getting_started/) for full 1D3V, 2D3V, and 3D3V simulation setups.

---

## License

`LingXiaoBoltz.jl` is licensed under the [MIT License](LICENSE).
