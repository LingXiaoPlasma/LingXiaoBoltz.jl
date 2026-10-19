---
---

# Demo 3: 1D Collisionless Hybrid Shock Tube {#Demo-3:-1D-Collisionless-Hybrid-Shock-Tube}

This tutorial demonstrates the simulation of a 1D3V collisionless hybrid Riemann shock tube in `VlasovDG.jl`. 

Shock tube problems are fundamental tests for compressible fluid and plasma dynamics. In kinetic hybrid plasmas, the hydrodynamic discontinuity dissolves into kinetic dispersive shock structures, dispersive whistler precursor trains, ion reflection, and ambipolar potential jumps.


---


## 1. Physical Formulation & Discontinuity Setup {#1.-Physical-Formulation-and-Discontinuity-Setup}

We initialize a coplanar magnetic Riemann problem with background normal field $B_x = 0.75\,B_0$ over $x \in [-8.0, 8.0]\,d_i$.

The initial discontinuity separates a high-density left state from a rarefied right state:
- **Left State ($x < 0$):** $n_L = 1.0, \qquad B_{y,L} = 1.0\,B_0, \qquad v_{\text{th},L} = 0.4$
    
- **Right State ($x > 0$):** $n_R = 0.2, \qquad B_{y,R} = -0.5\,B_0, \qquad v_{\text{th},R} = 0.3$
    

Across the transition at $x = 0$, the discontinuity is smoothed with a narrow tanh profile of half-width $\delta = 0.5\,d_i$:

$$n(x) = \frac{n_L + n_R}{2} - \frac{n_L - n_R}{2} \tanh\left(\frac{x}{\delta}\right)$$

$$B_y(x) = \frac{B_{y,L} + B_{y,R}}{2} - \frac{B_{y,L} - B_{y,R}}{2} \tanh\left(\frac{x}{\delta}\right)$$

As the discontinuity evolves, plasma flows from the high-pressure left state into the low-pressure right state, accelerating ions and inducing strong out-of-plane Hall electric fields $E_z = -\frac{1}{n} J_x B_y + \frac{1}{n} J_y B_x$.


---


## 2. Simulation Setup {#2.-Simulation-Setup}

We configure the 1D3V simulation with Neumann open boundary conditions:

```julia
using VlasovDG
using KernelAbstractions

# 1. Initialize Simulation struct
sim = Simulation(CPU();
    dim = 1,
    Nx = 32,
    Nv = (8, 8, 4),
    x_bounds = (-8.0, 8.0),
    v_bounds = ((-2.5, 2.5), (-2.0, 2.0), (-1.5, 1.5)),
    stepper = :ssp_rk3,
    cfl = 0.35,
    FT = Float64,
    FTF = Float64,
    qm = 1.0,
    Bx = 0.75,
    periodic_x = false
)

# 2. Set spatial fields along x
grid, fields = sim.grid, sim.fields
dx = grid.dx
for i in 1:grid.Nx
    x_cell = grid.xmin + (i - 0.5) * dx
    s = 0.5 * (1.0 - tanh(x_cell / 0.5))
    fields.By[i] = -0.5 + 1.5 * s
    fields.Bz[i] = 0.0
end

# 3. Initialize ion distribution functions f(x, v)
basis, pool, mgr = sim.basis, sim.pool, sim.mgr
ξ, dv, vmin = basis.ξ, grid.dv, grid.vmin

for b in 1:mgr.n_active
    for α in 1:4
        x = grid.xmin + (pool.block_coords[1, b] - 1) * dx + 0.5 * (ξ[α] + 1.0) * dx
        s = 0.5 * (1.0 - tanh(x / 0.5))
        n_local = 0.2 + 0.8 * s
        vth_local = 0.3 + 0.1 * s

        for δ in 1:4
            vz = vmin[3] + (pool.block_coords[4, b] - 1) * dv[3] + 0.5 * (ξ[δ] + 1.0) * dv[3]
            for γ in 1:4
                vy = vmin[2] + (pool.block_coords[3, b] - 1) * dv[2] + 0.5 * (ξ[γ] + 1.0) * dv[2]
                for β in 1:4
                    vx = vmin[1] + (pool.block_coords[2, b] - 1) * dv[1] + 0.5 * (ξ[β] + 1.0) * dv[1]
                    f_val = n_local * exp(-(vx^2 + vy^2 + vz^2) / (2.0 * vth_local^2)) / ((2π * vth_local^2)^1.5)
                    pool.f[β, γ, δ, α, b] = f_val
                end
            end
        end
    end
end
```



---


## 3. Running Time Integration & TimerOutputs Profiling {#3.-Running-Time-Integration-and-TimerOutputs-Profiling}

Advance the coupled shock tube using `run_simulation!`:

```julia
# Run coupled hybrid simulation to t = 0.2
run_simulation!(sim; tspan = (0.0, 0.2), dt = 0.005, verbose = false)

# Display section profiling
print_timer(stdout, sim.timer)
```


The resulting `TimerOutputs.jl` profile shows the distribution of computational work across RK3 sub-stages:

```text
 ──────────────────────────────────────────────────────────────────────────────────
 Section                   ncalls    time    %tot     avg     alloc    %tot     avg
 ──────────────────────────────────────────────────────────────────────────────────
 Vlasov DG RHS                 80   311ms   44.8%  3.88ms   72.5KiB    2.3%    928B
 Positivity Limiter            80   209ms   30.1%  2.61ms   55.0KiB    1.8%    704B
 Moment Reductions            120   168ms   24.2%  1.40ms   99.4KiB    3.2%    848B
 Boundary Conditions          120  3.28ms    0.5%  27.4μs         ∅       ∅       ∅
 Faraday Subcycling            80  1.92ms    0.3%  24.0μs   2.54MiB   83.0% 32.5KiB
 Field Solver (Ohm's Law)     120   278μs    0.0%  2.31μs    304KiB    9.7% 2.53KiB
 ──────────────────────────────────────────────────────────────────────────────────
```



---


## 4. Visualizing Shock Dynamics with CairoMakie {#4.-Visualizing-Shock-Dynamics-with-CairoMakie}

We evaluate the macroscopic density $n(x)$, transverse magnetic field $B_y(x)$, and ion bulk velocity $u_x(x)$ across the tube:


![](../assets/figures/fig_demo_shock_tube.png)


_Figure 3: Hybrid shock tube evolution at $t = 0.2$. (a) Plasma density $n(x)/n_0$ showing rarefaction fan propagating leftward and compression wave moving rightward. (b) Transverse magnetic field $B_y(x)/B_0$ exhibiting rotational wave transitions. (c) Ion bulk flow velocity $u_x(x)/v_A$ accelerating toward the low-density downstream region._


---


## 5. Summary & Key Takeaways {#5.-Summary-and-Key-Takeaways}
1. **Nonlinear Shock Evolution:** Captures rapid acceleration of ions into the low-density region and formation of steep dispersive fronts.
    
2. **Robust Positivity:** Density remains strictly positive ($n \ge 0.2$) across sharp gradients without spurious oscillations or negative overshoot.
    
3. **Reproducibility:** Run directly with `julia examples/demo_shock_tube.jl`.
    
