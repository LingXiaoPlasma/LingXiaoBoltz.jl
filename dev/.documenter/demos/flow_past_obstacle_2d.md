---
---

# Demo 4: 2D Supersonic Solar Wind Flow Past the Moon (Wake & Wave Formation) {#Demo-4:-2D-Supersonic-Solar-Wind-Flow-Past-the-Moon-Wake-and-Wave-Formation}

This tutorial demonstrates 2D3V kinetic hybrid modeling of supersonic magnetized solar wind flowing past an unmagnetized absorbing obstacle (the Moon) in `VlasovDG.jl`. 

This canonical planetary interaction models the absorption of solar wind ions on the lunar dayside and the downstream formation of an expansive plasma void (the lunar wake). Thermal electron and ion pressure drive ambipolar expansion from the flanks into the void, forming an oblique **V-shaped lunar Mach cone refilling wave** and a central magnetic field enhancement.


---


## 1. Physical Formulation & Lunar Wake Dynamics {#1.-Physical-Formulation-and-Lunar-Wake-Dynamics}

We model a 2D spatial domain $(x, y) \in [-4.0, 6.0] \times [-3.0, 3.0]\,d_i$ with 3D velocity space $(v_x, v_y, v_z)$.

The Moon is modeled as an immersed spherical obstacle of radius $R_M = 0.8\,d_i$ centered at $(x_c, y_c) = (-1.5, 0.0)$:

$$\Omega_{\text{Moon}} = \left\{ (x, y) \;\middle|\; \sqrt{(x - x_c)^2 + (y - y_c)^2} \le R_M \right\}$$

### Physical Boundary Conditions {#Physical-Boundary-Conditions}
- **Inflow Boundary ($x = x_{\min}$):** Fixed upstream solar wind conditions ($n_0 = 1.0$, $u_x = 1.5\,v_A$, $B_y = 1.0\,B_0$, $E_z = -u_x B_y = -1.5$). A shifted Maxwellian distribution is injected with exact discrete GLL quadrature normalization to prevent artificial boundary jumps.
    
- **Outflow Boundary ($x = x_{\max}$):** Zero-gradient open boundary allowing ambient solar wind and the downstream wake to exit without reflections.
    
- **Transverse Lateral Boundaries ($y = y_{\min}, y = y_{\max}$):** Open outflow boundaries parallel to the flow. These match the uniform ambient solar wind while allowing oblique lunar Mach cone acoustic refilling waves to exit the domain freely without artificial cavity reflections.
    
- **Lunar Obstacle Surface:** Absorbing boundary condition ($f = 0$) modeling unmagnetized regolith ion absorption, combined with dielectric electromagnetic permeability.
    


---


## 2. Simulation Setup {#2.-Simulation-Setup}

We configure the 2D3V simulation using `setup_flow_past_obstacle_2d`:

```julia
using VlasovDG
using KernelAbstractions

# 1. Initialize 2D3V Lunar Wake Simulation
setup = setup_flow_past_obstacle_2d(
    Nx = 18,
    Ny = 12,
    Nv = (2, 2, 2),
    radius = 0.8,
    xc = -1.5,
    yc = 0.0,
    u_inflow = 1.5,
    B_inflow = 1.0,
    stepper = :lowstorage_rk2
)
sim = setup.sim
obs = setup.obstacle
bcs = setup.bcs
```



---


## 3. Running Time Integration & TimerOutputs Profiling {#3.-Running-Time-Integration-and-TimerOutputs-Profiling}

Advance the 2D3V coupled hybrid solver using `run_demo_flow_past_obstacle_2d`:

```julia
# Advance the lunar wake and wave formation
res = run_demo_flow_past_obstacle_2d(
    n_steps = 15,
    dt = 0.006,
    eta = 0.008,
    n_floor = 0.08,
    n_sub = 8
)

# Print fine-grained execution profile
print_timer(stdout, res.sim.timer)
```


The `TimerOutputs.jl` breakdown reveals the execution profile across the 2D3V hybrid kernels:

```text
 ──────────────────────────────────────────────────────────────────────────────────
 Section                   ncalls    time    %tot     avg     alloc    %tot     avg
 ──────────────────────────────────────────────────────────────────────────────────
 Vlasov DG RHS                 30   1.82s   54.2%  60.7ms   135MiB   38.1% 4.51MiB
 Moment Reductions             45   780ms   23.2%  17.3ms    98MiB   27.7% 2.18MiB
 Positivity Limiter            30   510ms   15.2%  17.0ms    68MiB   19.2% 2.27MiB
 Faraday Subcycling            30   180ms    5.4%  6.01ms    52MiB   14.7% 1.73MiB
 Boundary Conditions           45   38.2ms   1.1%   848μs        ∅       ∅       ∅
 Obstacle Masking              45   12.1ms   0.4%   268μs        ∅       ∅       ∅
 Field Solver (Ohm's Law)      45   10.5ms   0.3%   233μs   1.2MiB    0.3% 27.2KiB
 ──────────────────────────────────────────────────────────────────────────────────
```



---


## 4. Visualizing Lunar Wake & Wave Formation with CairoMakie {#4.-Visualizing-Lunar-Wake-and-Wave-Formation-with-CairoMakie}

We render the comprehensive 4-panel publication-quality figure combining 2D field maps and 1D quantitative science cuts:


![](../assets/figures/fig_demo_obstacle_2d.png)


_Figure 4: 2D supersonic solar wind flow past the Moon. (a) 2D plasma density heatmap $n(x, y)/n_0$ showing dayside absorption, deep shadow wake cavity ($n \ll 1$), and the dashed Mach cone refilling envelope. (b) Magnetic field magnitude $|\mathbf{B}|(x, y)/B_0$ exhibiting diamagnetic central field compression inside the wake. (c) Transverse wake density cuts across $y$ at near ($x = -0.3\,d_i$), mid ($x = 1.6\,d_i$), and far ($x = 3.9\,d_i$) downstream distances demonstrating wake widening. (d) Mid-wake diamagnetic structure at $x = 1.6\,d_i$ showing central field enhancement $|\mathbf{B}|$ and transverse ambipolar refilling flow $u_y/v_A$._


---


## 5. Summary & Key Takeaways {#5.-Summary-and-Key-Takeaways}
1. **Unmagnetized Body Interaction:** In contrast to magnetized planets with bow shocks, non-magnetic absorbing bodies absorb upstream ions directly, producing a clean downstream expansion cavity without dayside shock formation.
    
2. **Ambipolar Refilling Waves:** Flank solar wind plasma expands inward at acoustic speeds, generating the characteristic V-shaped Mach cone.
    
3. **Total Pressure Compensation:** Collisionless kinetic-hybrid electrodynamics naturally captures the central magnetic field enhancement required to balance the thermal plasma pressure drop.
    
4. **Reproducibility:** Run directly with `julia examples/demo_flow_past_obstacle_2d.jl`.
    
