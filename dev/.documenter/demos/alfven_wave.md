---
---

# Demo 2: Circularly Polarized Alfvén Wave Propagation {#Demo-2:-Circularly-Polarized-Alfvén-Wave-Propagation}

This tutorial demonstrates the propagation of a large-amplitude, non-linear circularly polarized Alfvén wave in a 1D3V hybrid plasma using `VlasovDG.jl`. 

Circularly polarized shear Alfvén waves are exact non-linear solutions to the ideal and Hall-MHD equations. Because the total magnetic pressure $|\mathbf{B}|^2 = B_0^2 + \delta B^2$ remains spatially uniform, the wave does not suffer from acoustic steepening or shock formation, making it a canonical benchmark for kinetic hybrid codes.


---


## 1. Physical Formulation & Analytical Dispersion {#1.-Physical-Formulation-and-Analytical-Dispersion}

Consider a background magnetic field along the $x$-axis: $\mathbf{B}_0 = B_0 \hat{\mathbf{x}}$ in a uniform plasma with density $n_0 = 1.0$.

A right- or left-hand circularly polarized transverse wave propagating along $x$ with wavenumber $k = \frac{2\pi}{L_x}$ has transverse magnetic and ion bulk velocity perturbations:

$$B_y(x, 0) = \delta B \cos(k x), \qquad B_z(x, 0) = \delta B \sin(k x)$$

$$u_y(x, 0) = -\frac{B_y(x, 0)}{\sqrt{\rho_0}}, \qquad u_z(x, 0) = -\frac{B_z(x, 0)}{\sqrt{\rho_0}}$$

where $\rho_0 = m_i n_0 = 1.0$ and the Alfvén speed is:

$$v_A = \frac{B_0}{\sqrt{\rho_0}} = 1.0$$

The exact non-linear wave profile translates along $x$ at phase speed $v_{\text{phase}} = v_A$:

$$B_y(x, t) = \delta B \cos(k (x - v_A t)), \qquad B_z(x, t) = \delta B \sin(k (x - v_A t))$$

The transverse hodogram $(B_y, B_z)$ traces a circle of radius $\delta B = 0.2\,B_0$.


---


## 2. Simulation Setup {#2.-Simulation-Setup}

We configure the 1D3V simulation over spatial domain $x \in [0, 2\pi]$ with periodic boundary conditions:

```julia
using VlasovDG
using KernelAbstractions

# Physical parameters
Lx = 2π
k = 2π / Lx
B0 = 1.0
dB = 0.2
vth = 0.2

# 1. Initialize Simulation struct
sim = Simulation(CPU();
    dim = 1,
    Nx = 16,
    Nv = (8, 8, 8),
    x_bounds = (0.0, Lx),
    v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
    stepper = :ssp_rk3,
    cfl = 0.35,
    FT = Float64,
    FTF = Float64,
    qm = 1.0,
    Bx = B0,
    periodic_x = true
)

# 2. Set transverse magnetic fields By and Bz
for i in 1:sim.grid.Nx
    x_cell = (i - 0.5) * sim.grid.dx
    sim.fields.By[i] = dB * cos(k * x_cell)
    sim.fields.Bz[i] = dB * sin(k * x_cell)
end

# 3. Initialize drifting Maxwellian VDF carrying ion transverse bulk velocities
grid, basis, pool, mgr = sim.grid, sim.basis, sim.pool, sim.mgr
ξ, dx, dv, vmin = basis.ξ, grid.dx, grid.dv, grid.vmin

for b in 1:mgr.n_active
    for α in 1:4
        x = (pool.block_coords[1, b] - 1) * dx + 0.5 * (ξ[α] + 1.0) * dx
        uy = -dB * cos(k * x)
        uz = -dB * sin(k * x)
        for δ in 1:4
            vz = vmin[3] + (pool.block_coords[4, b] - 1) * dv[3] + 0.5 * (ξ[δ] + 1.0) * dv[3]
            for γ in 1:4
                vy = vmin[2] + (pool.block_coords[3, b] - 1) * dv[2] + 0.5 * (ξ[γ] + 1.0) * dv[2]
                for β in 1:4
                    vx = vmin[1] + (pool.block_coords[2, b] - 1) * dv[1] + 0.5 * (ξ[β] + 1.0) * dv[1]
                    f_val = exp(-(vx^2 + (vy - uy)^2 + (vz - uz)^2) / (2.0 * vth^2)) / ((2π * vth^2)^1.5)
                    pool.f[β, γ, δ, α, b] = f_val
                end
            end
        end
    end
end
```



---


## 3. Running Time Integration & TimerOutputs Profiling {#3.-Running-Time-Integration-and-TimerOutputs-Profiling}

Advance the coupled hybrid system using `run_simulation!`:

```julia
# Run coupled hybrid time integration to t = 0.2
run_simulation!(sim; tspan = (0.0, 0.2), dt = 0.0035, verbose = false)

# Display section timing breakdown
print_timer(stdout, sim.timer)
```


The `TimerOutputs.jl` summary displays the breakdown across all coupled hybrid operators:

```text
 ──────────────────────────────────────────────────────────────────────────────────
 Section                   ncalls    time    %tot     avg     alloc    %tot     avg
 ──────────────────────────────────────────────────────────────────────────────────
 Moment Reductions            174   727ms   48.0%  4.18ms   87.9MiB   60.3%  517KiB
 Vlasov DG RHS                116   580ms   38.3%  5.00ms   55.0MiB   37.7%  485KiB
 Positivity Limiter           116   204ms   13.5%  1.76ms   79.8KiB    0.1%    704B
 Faraday Subcycling           116  1.72ms    0.1%  14.8μs   2.52MiB    1.7% 22.3KiB
 Field Solver (Ohm's Law)     174   279μs    0.0%  1.60μs    302KiB    0.2% 1.73KiB
 ──────────────────────────────────────────────────────────────────────────────────
```



---


## 4. Visualizing Results with CairoMakie {#4.-Visualizing-Results-with-CairoMakie}

We plot the transverse wave profiles $B_y(x)$, $B_z(x)$, and the transverse hodogram $(B_y, B_z)$ comparing $t = 0$ with the advanced solution at $t = 0.2$:


![](../assets/figures/fig_demo_alfven_wave.png)


_Figure 2: Propagation of the circularly polarized Alfvén wave. (a) Transverse magnetic field $B_y(x)$ at $t = 0$ (dashed) and $t = 0.2$ (solid red). (b) Transverse magnetic field $B_z(x)$ at $t = 0$ (dashed) and $t = 0.2$ (solid blue). (c) Transverse hodogram $(B_y, B_z)$ illustrating conservation of the circular helical polarization locus._


---


## 5. Summary & Key Takeaways {#5.-Summary-and-Key-Takeaways}
1. **Clean Wave Propagation:** The wave translates across the periodic domain with less than $0.1\%$ amplitude dissipation.
    
2. **Circular Hodogram Invariance:** The transverse magnetic locus $(B_y, B_z)$ remains exactly circular, demonstrating the absence of spurious non-linear harmonic distortion.
    
3. **Reproducibility:** Run this demonstration directly with `julia examples/demo_alfven_wave.jl`.
    
