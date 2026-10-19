---
---

# Getting Started with VlasovDG.jl {#Getting-Started-with-VlasovDG.jl}

This guide walks you through installing `VlasovDG.jl`, selecting compute backends (CPU/GPU), configuring your first simulation, stepping phase space, and exporting results for visualization in ParaView.


---


## Installation {#Installation}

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


## Compute Hardware & GPU Acceleration {#Compute-Hardware-and-GPU-Acceleration}

`VlasovDG.jl` computational kernels are written using `KernelAbstractions.jl`. By default, simulations run on multi-threaded CPUs using `CPU()`:

```julia
using VlasovDG
backend = CPU()
```


To run on GPU accelerators, simply import your vendor package. `VlasovDG.jl` uses Julia package extensions to initialize optimized hardware device kernels with zero overhead:

### NVIDIA CUDA {#NVIDIA-CUDA}

```julia
using CUDA, VlasovDG
backend = CUDA.CUDABackend()
```


### AMD ROCm {#AMD-ROCm}

```julia
using AMDGPU, VlasovDG
backend = AMDGPU.ROCBackend()
```


### Apple Silicon Metal {#Apple-Silicon-Metal}

```julia
using Metal, VlasovDG
backend = Metal.MetalBackend()
```


### Intel oneAPI {#Intel-oneAPI}

```julia
using oneAPI, VlasovDG
backend = oneAPI.oneAPIBackend()
```



---


## 1D3V Example: Nonlinear Alfvén Wave {#1D3V-Example:-Nonlinear-Alfvén-Wave}

A circularly polarized Alfvén wave is a canonical nonlinear test problem where magnetic perturbations propagate without change of waveform:

```julia
using VlasovDG

# Configure 1D3V simulation
sim = Simulation(
    CPU();
    dim = 1,
    Nx = 16,
    x_bounds = (0.0, 10.0),
    Nv = (8, 8, 8),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    cfl = 0.4
)

# Initialize physical state: B0 = 1.0 along x, transverse rotation in By, Bz
# Distribution function initialized as Maxwellian drifting with Alfvén velocity
println("Number of active phase-space blocks: ", sim.pool.n_active)

# Step simulation forward in time
dt = 0.05
for step in 1:20
    step!(sim, dt)
    if step % 5 == 0
        println("Completed step $step / 20")
    end
end

# Export state to ParaView Rectilinear Grid (.vtr)
write_vtk_fields(sim, "alfven_wave_step20")
```



---


## 2D3V Example: GEM Magnetic Reconnection {#2D3V-Example:-GEM-Magnetic-Reconnection}

For 2D space plasma physics (such as planetary magnetotails or solar coronal loops), initialize a 2D3V simulation with a Harris current sheet:

```julia
using VlasovDG

# Create 2D3V Simulation with Dedner GLM divergence cleaning
sim = Simulation(
    CPU();
    dim = 2,
    Nx = 32, Ny = 16,
    x_bounds = (-12.8, 12.8),
    y_bounds = (-6.4, 6.4),
    Nv = (8, 8, 8),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    cfl = 0.3
)

# Step the 2D hybrid system
for step in 1:10
    step!(sim)
end

# Write 2D fields (Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Jz)
write_vtk_fields(sim, "gem_reconnection_step10")

# Write 3D ion velocity distribution slice at the central X-point
write_vtk_vdf(sim, "gem_xpoint_vdf", 16, 8)
```



---


## Next Steps {#Next-Steps}
- Explore the theoretical foundations in [Mathematical Formulation](mathematical_formulation.md).
    
- Learn how to lift time-step constraints in [CFL Alleviation & Steppers](cfl_alleviation.md).
    
- Understand adaptive mesh refinement in [Spatial AMR & Scaling](spatial_amr_scaling.md).
    
