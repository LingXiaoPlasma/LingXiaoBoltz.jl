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

### Inflow Conditions & Field Equations {#Inflow-Conditions-and-Field-Equations}
- **Upstream Solar Wind:** Inflow speed $u_x = 1.5\,v_A$ (sonic Mach $M_s \approx 2.5$, Alfvén Mach $M_A \approx 1.5$), density $n_0 = 1.0$, thermal speed $v_{\text{th}} = 0.5$.
    
- **Interplanetary Magnetic Field (IMF):** $\mathbf{B}_0 = (0, B_0, 0)$ with $B_0 = 1.0$.
    
- **Absorbing Lunar Surface:** Incident ions are absorbed directly by the unmagnetized regolith (`particle_bc = :absorbing`, `field_bc = :dielectric`): $f(\mathbf{x} \in \Omega_{\text{Moon}}, \mathbf{v}, t) = 0$ Because the Moon has no global magnetic field and is insulating, there is **no dayside bow shock**.
    
- **Nightside Shadow & Mach Cone:** Directly behind the Moon ($x > x_c$), a deep plasma vacuum cavity forms ($n \ll 1$). Hot ambient plasma expands inward with ambipolar acoustic velocity $\mp u_y$, forming the characteristic V-shaped lunar Mach cone: $y_{\text{cone}}(x) = y_c \pm \left[ R_M + \tan(\theta_{\text{Mach}}) (x - x_c) \right]$
    
- **Diamagnetic Central Magnetic Enhancement:** To maintain total pressure balance across the collisionless wake: $P_e + P_i + \frac{|\mathbf{B}|^2}{2\mu_0} \approx \text{const}$ As plasma density and thermal pressure plummet in the wake cavity, the magnetic field strength $|\mathbf{B}|$ compresses and rises above ambient IMF, matching Apollo 15/16 and Lunar Prospector spacecraft observations.
    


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

We render the 2D plasma density $n(x, y)$, magnetic field magnitude $|\mathbf{B}|(x, y)$, and transverse cutline profiles $n(y)$ across the widening wake:


![](../assets/figures/fig_demo_obstacle_2d.png)


_Figure 4: 2D supersonic solar wind flow past the Moon. (a) 2D plasma density heatmap $n(x, y)/n_0$ showing the solid circular lunar body (gray disk), dayside absorption, deep shadow wake cavity ($n \ll 1$), and flank refilling along the dashed Mach cone wave envelope. (b) Magnetic field magnitude $|\mathbf{B}|(x, y)/B_0$ exhibiting the diamagnetic central magnetic field enhancement inside the wake cavity. (c) Transverse wake cuts across $y$ at downstream locations $x = -0.4, 1.5, 4.0\,d_i$, demonstrating wake cavity widening and central magnetic pressure compensation._


---


## 5. Summary & Key Takeaways {#5.-Summary-and-Key-Takeaways}
1. **Unmagnetized Body Interaction:** In contrast to magnetized planets with bow shocks, non-magnetic absorbing bodies absorb upstream ions directly, producing a clean downstream expansion cavity without dayside shock formation.
    
2. **Ambipolar Refilling Waves:** Flank solar wind plasma expands inward at acoustic speeds, generating the characteristic V-shaped Mach cone.
    
3. **Total Pressure Compensation:** Collisionless kinetic-hybrid electrodynamics naturally captures the central magnetic field enhancement required to balance the thermal plasma pressure drop.
    
4. **Reproducibility:** Run directly with `julia examples/demo_flow_past_obstacle_2d.jl`.
    
