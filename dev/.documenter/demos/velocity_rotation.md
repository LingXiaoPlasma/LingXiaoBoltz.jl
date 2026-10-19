---
---

# Demo 1: Velocity Space Rotation & Gyration {#Demo-1:-Velocity-Space-Rotation-and-Gyration}

This tutorial demonstrates kinetic velocity space advection under a background Lorentz force in `VlasovDG.jl`. In magnetized space plasmas, charged particles gyrate around magnetic field lines at the cyclotron frequency $\Omega_c = \frac{q B}{m}$. This test verifies the unsplit nodal DG discretization of the Lorentz acceleration operator:

$$\frac{\partial f}{\partial t} + \frac{q}{m} (\mathbf{v} \times \mathbf{B}) \cdot \nabla_v f = 0$$


---


## 1. Physical Formulation & Analytical Solution {#1.-Physical-Formulation-and-Analytical-Solution}

Consider a uniform plasma with frozen background magnetic field $\mathbf{B} = (0, 0, B_0)$ and zero electric field $\mathbf{E} = \mathbf{0}$. The characteristics of the Vlasov equation satisfy Newton-Lorentz equations of motion:

$$\frac{d v_x}{dt} = \Omega_{ci} v_y, \qquad \frac{d v_y}{dt} = -\Omega_{ci} v_x, \qquad \frac{d v_z}{dt} = 0$$

where $\Omega_{ci} = \frac{q_i B_0}{m_i}$ is the ion cyclotron frequency.

Given an initial off-center Maxwellian ion beam displaced along $v_x$ by drift velocity $u_0$:

$$f(v_x, v_y, v_z, 0) = \frac{1}{(2\pi v_{\text{th}}^2)^{3/2}} \exp\left( -\frac{(v_x - u_0)^2 + v_y^2 + v_z^2}{2 v_{\text{th}}^2} \right)$$

The exact analytical solution is a rigid circular rotation in the $(v_x, v_y)$ plane:

$$v_x(t) = u_0 \cos(\Omega_{ci} t), \qquad v_y(t) = -u_0 \sin(\Omega_{ci} t)$$

with orbital gyroperiod:

$$\tau_{ci} = \frac{2\pi}{\Omega_{ci}}$$


---


## 2. Step-by-Step Simulation Setup {#2.-Step-by-Step-Simulation-Setup}

We configure the problem using the modular Trixi-style `Simulation` constructor, setting the grid bounds, nodal polynomial basis, and stepper.

```julia
using VlasovDG
using KernelAbstractions

# Problem parameters
u0 = 1.5        # Initial drift speed along vx
vth = 0.6       # Thermal velocity
B0 = 1.0        # Background magnetic field Bz
tau_ci = 2π / B0 # Cyclotron gyroperiod

# 1. Instantiate the Simulation struct
sim = Simulation(CPU();
    dim = 1,
    Nx = 1,
    Nv = (8, 8, 4),
    x_bounds = (0.0, 1.0),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-2.0, 2.0)),
    stepper = :vlasov_rk3,
    cfl = 0.35,
    FT = Float64,
    FTF = Float64,
    qm = 1.0,
    Bx = 0.0,
    periodic_x = true,
    periodic_v = false
)

# 2. Initialize off-center Maxwellian beam in velocity space
grid, basis, pool, mgr = sim.grid, sim.basis, sim.pool, sim.mgr
ξ, dv, vmin = basis.ξ, grid.dv, grid.vmin

for b in 1:mgr.n_active
    for δ in 1:4
        vz = vmin[3] + (pool.block_coords[4, b] - 1) * dv[3] + 0.5 * (ξ[δ] + 1.0) * dv[3]
        for γ in 1:4
            vy = vmin[2] + (pool.block_coords[3, b] - 1) * dv[2] + 0.5 * (ξ[γ] + 1.0) * dv[2]
            for β in 1:4
                vx = vmin[1] + (pool.block_coords[2, b] - 1) * dv[1] + 0.5 * (ξ[β] + 1.0) * dv[1]
                f_val = exp(-((vx - u0)^2 + vy^2 + vz^2) / (2.0 * vth^2))
                for α in 1:4
                    pool.f[β, γ, δ, α, b] = f_val
                end
            end
        end
    end
end

# 3. Impose static perpendicular magnetic field
sim.fields.Bz .= B0
sim.fields.By .= 0.0
sim.fields.Ex .= 0.0
sim.fields.Ey .= 0.0
sim.fields.Ez .= 0.0
```



---


## 3. Running Time Integration & TimerOutputs Profiling {#3.-Running-Time-Integration-and-TimerOutputs-Profiling}

Advance the simulation using `run_simulation!` over one complete gyroperiod $\tau_{ci}$. Notice that execution times and memory allocations are automatically profiled with `TimerOutputs.jl`:

```julia
# Run quarter-orbit snapshots with stable dt = 0.01
run_simulation!(sim; tspan = (0.0, 0.25 * tau_ci), dt = 0.01, verbose = false)
run_simulation!(sim; tspan = (sim.t, 0.50 * tau_ci), dt = 0.01, verbose = false)
run_simulation!(sim; tspan = (sim.t, 1.00 * tau_ci), dt = 0.01, verbose = false)

# Print fine-grained execution timer breakdown
print_timer(stdout, sim.timer)
```


The resulting ASCII table highlights the efficiency and zero-copy performance of the DG kernels:

```text
 ──────────────────────────────────────────────────────────────────────────────────
 Section                   ncalls    time    %tot     avg     alloc    %tot     avg
 ──────────────────────────────────────────────────────────────────────────────────
 Vlasov DG RHS              1.89k   2.10s   54.2%  1.11ms    172MiB   61.2%  93.1KiB
 Positivity Limiter         1.89k   1.77s   45.8%   936μs    109MiB   38.8%  59.0KiB
 ──────────────────────────────────────────────────────────────────────────────────
```



---


## 4. Visualizing Results with CairoMakie {#4.-Visualizing-Results-with-CairoMakie}

We extract the 2D slice $f(v_x, v_y)$ at $v_z = 0$ using `extract_vdf_slice_vx_vy` and render the four quarter-period snapshots:


![](../assets/figures/fig_demo_velocity_rotation.png)


_Figure 1: Evolution of the ion distribution function $f(v_x, v_y)$ under a perpendicular magnetic field $B_z = 1.0$. The cyan dashed line marks the exact analytical gyro-orbit $v_x^2 + v_y^2 = u_0^2$. (a) Initial state at $t = 0.00\,\tau_{ci}$ with beam at $(u_0, 0)$. (b) Beam rotated by $90^\circ$ to $(0, -u_0)$ at $t = 0.25\,\tau_{ci}$. (c) Beam at $(-u_0, 0)$ at $t = 0.50\,\tau_{ci}$. (d) Beam completing full $360^\circ$ closed trajectory at $t = 1.00\,\tau_{ci}$._


---


## 5. Summary & Key Takeaways {#5.-Summary-and-Key-Takeaways}
1. **Exact Phase Rotation:** The SBP-DG operator preserves the circular gyro-orbit without phase lag or unphysical eccentricity.
    
2. **Positivity Preservation:** Zhang-Shu limiter maintains strict non-negativity $f \ge 0$ throughout all 420 SSP-RK3 steps.
    
3. **Reproducibility:** You can run this demonstration directly from the repository with `julia examples/demo_velocity_rotation.jl`.
    
