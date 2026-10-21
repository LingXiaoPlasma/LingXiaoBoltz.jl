# Getting Started with VlasovDG.jl

This guide walks you through installing `VlasovDG.jl`, selecting compute backends (CPU/GPU), the basic simulation workflow, and exporting results for visualization.

---

## Installation

`VlasovDG.jl` is implemented in pure Julia. To install the development version from GitHub, open the Julia REPL and enter Pkg mode by pressing `]`:

```julia
pkg> add https://github.com/henry2004y/VlasovDG.jl.git
```

Or programmatically:

```julia
using Pkg
Pkg.add(url="https://github.com/henry2004y/VlasovDG.jl.git")
```

---

## Compute Hardware & GPU Acceleration

`VlasovDG.jl` computational kernels are written using `KernelAbstractions.jl`. By default, simulations run on multi-threaded CPUs using `CPU()`:

```julia
using VlasovDG
backend = CPU()
```

To run on a GPU accelerator, import your vendor package and pass its backend. `VlasovDG.jl` ships one
package extension, for NVIDIA CUDA, which provides device workspace allocation, pinned host staging and
device identification:

```julia
using CUDA, VlasovDG
backend = CUDA.CUDABackend()
```

> [!WARNING]
> Kernel *execution* on a CUDA device is currently blocked upstream: `CUDACore` requires
> `KernelAbstractions = "0.9.38"`, while the kernels are written against the 0.10 macro semantics and
> no resolvable CUDA release accepts KA 0.10. CPU execution is the only fully verified path today.

Other vendors are reached through `KernelAbstractions.jl` directly — no package-specific extension is
shipped for them. Bring your own vendor package and pass its backend:

```julia
using AMDGPU, VlasovDG
backend = AMDGPU.ROCBackend()      # likewise Metal.MetalBackend(), oneAPI.oneAPIBackend()
```

> [!NOTE]
> GPU kernels are written portably with `KernelAbstractions.jl`. Only the multi-threaded CPU backend
> (`CPU()`) is covered by CI. See the [Support Matrix](support_matrix.md) §2 for the current status of
> every backend.

---

## Basic Simulation Workflow

Running a simulation in `VlasovDG.jl` follows a four-step pipeline:

### 1. Configure the Simulation
Choose your compute backend and define spatial and velocity domain bounds, element counts, polynomial degree, and CFL limit:

```julia
using VlasovDG

# Create a simulation instance (e.g., 1D3V hybrid system)
sim = Simulation(
    CPU();
    dim = 1,                                        # 1D spatial domain (x)
    Nx = 32,                                        # Number of spatial elements
    x_bounds = (0.0, 10.0),                         # Spatial domain extent [0, 10]
    Nv = (8, 8, 8),                                 # Velocity elements (vx, vy, vz)
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    cfl = 0.4
)
```

### 2. Initialize Fields & Distribution Functions
The hybrid solver couples macroscopic electromagnetic fields $(\mathbf{B}, \mathbf{E})$ with kinetic ion distribution functions $f(\mathbf{x}, \mathbf{v}, t)$ stored in a dynamic block-sparse phase-space pool:

```julia
# Inspect the active velocity blocks allocated in phase space
println("Active phase-space blocks: ", sim.pool.n_active)
```

### 3. Step Forward in Time
Advance the coupled system using automatic CFL calculation, adaptive PID control, or manual time stepping:

```julia
# Option A: Automatic CFL-constrained time stepping
for step in 1:100
    dt = step!(sim; cfl = 0.4)
    if step % 20 == 0
        println("Step $step: t = $(round(sim.t, digits=3)), dt = $(round(dt, digits=4))")
    end
end

# Option B: Adaptive PID time-step controller across shocks and reconnection transients
controller = PIDTimeStepController(cfl = 0.35, safety = 0.9)
for step in 1:100
    dt = step_adaptive!(sim, controller)
    if step % 20 == 0
        println("Step $step: t = $(round(sim.t, digits=3)), dt = $(round(dt, digits=4))")
    end
end

# Option C: Fixed manual time step
step!(sim; dt = 0.05)
```

### 4. Diagnostics & Visualization Export
Export macroscopic plasma moments and fields to ParaView rectilinear `.vtr` files, or write 3D velocity distribution slices:

```julia
# Export macroscopic fields (B, E, n, u, Pe)
write_vtk_fields("output_fields_step100", sim)

# Export 3D ion velocity distribution function slice at a spatial element (e.g. ix = 16)
write_vtk_vdf("output_vdf_step100", sim, 16)
```

---

## Choosing the physics options

Four keywords cover most of the variation between runs. Each links to a page with the details and a
runnable example.

| Choice | Keyword | Read more |
| :--- | :--- | :--- |
| Polynomial degree | `P = 4` (default; supported `2…5`) | [Degree and Basis](degree_and_basis.md) |
| Electron closure | `electron_model = :isothermal` (`:pe`, `:cgl`, `:inertial`) | [Electron Closures & Collisions](electron_and_collisions.md) |
| Collisions | `CoulombCollisionOperator` + `step_multispecies_*!` | [Electron Closures & Collisions](electron_and_collisions.md) |
| Multiple ranks | `partition = create_domain_partition_3d(...)` | [Distributed MPI](distributed_mpi.md) |

```julia
# A run with a higher degree and a double-adiabatic electron closure
sim = Simulation(
    CPU();
    dim = 2, Nx = 32, Ny = 16, Nv = (4, 4, 4),
    x_bounds = (-8.0, 8.0), y_bounds = (-4.0, 4.0),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    P = 5,
    Te = 0.5,
    electron_model = :cgl
)
```

Everything the package supports — and everything it does not — is listed in the
[Support Matrix](support_matrix.md).

---

## Runnable Tutorials & Demos

For complete, physics-verified simulation setups, explore the dedicated tutorial demos:

- **[Velocity Space Gyration](demos/velocity_rotation.md):** Single-particle Lorentz acceleration and Boris rotational splitting.
- **[Circularly Polarized Alfvén Wave](demos/alfven_wave.md):** Non-linear wave propagation in 1D3V hybrid plasma.
- **[1D Hybrid Shock Tube](demos/shock_tube.md):** Collisionless Riemann problem, shock formation, and open boundary buffers.
- **[2D Lunar Wake & Waves](demos/flow_past_obstacle_2d.md):** Supersonic plasma expansion past an absorbing obstacle.
- **[2D Planetary Magnetosphere](demos/magnetosphere_2d.md):** Supersonic flow past a conducting dipolar obstacle with day-side reconnection.
- **[GEM Magnetic Reconnection](demos/gem_reconnection.md):** 2D Harris current sheet and Hall quadrupolar magnetic field.
- **[Kinetic Landau Damping](demos/landau_damping.md):** Linear collisionless phase mixing and electric energy damping.
- **[Two-Stream Instability](demos/two_stream.md):** Electrostatic wave growth and nonlinear phase-space vortex trapping.
