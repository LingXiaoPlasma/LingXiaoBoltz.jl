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

To run on GPU accelerators, import your vendor package. `VlasovDG.jl` uses Julia package extensions to initialize optimized hardware device kernels with zero overhead:

### NVIDIA CUDA
```julia
using CUDA, VlasovDG
backend = CUDA.CUDABackend()
```

### AMD ROCm
```julia
using AMDGPU, VlasovDG
backend = AMDGPU.ROCBackend()
```

### Apple Silicon Metal
```julia
using Metal, VlasovDG
backend = Metal.MetalBackend()
```

### Intel oneAPI
```julia
using oneAPI, VlasovDG
backend = oneAPI.oneAPIBackend()
```

> [!NOTE]
> GPU kernels are written portably with `KernelAbstractions.jl`. Multi-threaded CPU (`CPU()`) and NVIDIA GPUs (`CUDA.CUDABackend()`) are the primary verified targets. Support for AMDGPU, Metal, and oneAPI follows the KernelAbstractions ecosystem and is experimental.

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
