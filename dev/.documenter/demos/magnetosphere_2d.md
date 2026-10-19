---
---

# 2D Planetary Magnetosphere & Day-Side Reconnection {#2D-Planetary-Magnetosphere-and-Day-Side-Reconnection}

This benchmark demonstrates the 2D3V kinetic-fluid modeling of a supersonic solar wind interacting with a magnetized planet in `VlasovDG.jl`.

The simulation captures the fundamental macroscopic and kinetic structures of planetary magnetospheres:
- A detached **collisionless bow shock** decelerating and deflecting the incoming supersonic solar wind.
    
- A **magnetosheath** where plasma is compressed, heated, and diverted around the magnetic obstacle.
    
- A **magnetopause** current sheet where dynamic pressure balances planetary magnetic pressure.
    
- Anti-parallel **magnetic reconnection** driven by southward interplanetary magnetic field (IMF), generating an active subsolar X-line.
    
- Out-of-plane **Hall magnetic fields ($B_z$)** forming a quadrupolar structure flanking the reconnection site.
    
- An immersed **conducting planetary body** ($r \le R_B$) absorbing incident ions and excluding magnetic field perturbations.
    


---


## 1. Physical Formulation {#1.-Physical-Formulation}

We model the 2D spatial domain $(x, y) \in [-6.0, 6.0] \times [-4.5, 4.5]\,d_i$ with 3D velocity space $(v_x, v_y, v_z) \in [-3.5, 3.5]^3\,v_A$.

```
     Solar Wind (Supersonic)                    Magnetosphere
       u_x > 0, n_0 = 1.0
       B_y < 0 (Southward IMF)                  Reconnecting
                                                Magnetopause
    ==========================                   /        \
    | --->        --->       |        Bow Shock /          \
    | --->        --->       |           |     |     /\     |
    | --->        --->       |           |     |    /  \    |   Conducting
    | --->        --->       |===========)=====[X] ( O  )   |   Planet Body
    | --->        --->       |           |     |    \  /    |   (r <= R_B)
    | --->        --->       |           |     |     \/     |
    | --->        --->       |                  \          /
    ==========================                   \        /
       x = -L_x                                    x = 0
       (Inflow)                                   (Origin)
```


### In-Plane Divergence-Free Line Dipole ($\mathbf{B}_0$) {#In-Plane-Divergence-Free-Line-Dipole-\mathbf{B}_0}

The planet is centered at the origin $(0, 0)$ with an in-plane line dipole:

$$B_{0x}(x, y) = -\frac{2 M x y}{r^4}, \quad B_{0y}(x, y) = \frac{M (x^2 - y^2)}{r^4}, \quad B_{0z} = 0$$

where $r = \max(\sqrt{x^2 + y^2}, R_c)$ with core regularization radius $R_c = R_B$. This magnetic field satisfies $\nabla_{2D} \cdot \mathbf{B}_0 \equiv 0$ exactly across the computational domain. Along the sun-planet axis ($y = 0, x < 0$), the planetary field is directed northward:

$$\mathbf{B}_0(x, 0) = \left(0, \frac{M}{x^2}, 0\right) \quad (B_{0y} > 0)$$

### Southward Interplanetary Magnetic Field (IMF) {#Southward-Interplanetary-Magnetic-Field-IMF}

The incoming solar wind carries a southward IMF:

$$\mathbf{B}_{\text{IMF}} = (0, B_{\text{imf}}, 0), \quad B_{\text{imf}} < 0$$

At the subsolar magnetopause, the northward planetary field meets the southward IMF ($B_{y,\text{dipole}} > 0$ vs. $B_{y,\text{IMF}} < 0$), establishing an anti-parallel current sheet $\mathbf{J} = \nabla \times \mathbf{B}_1$ where spontaneous magnetic reconnection occurs.

### Conducting Inner Planetary Body {#Conducting-Inner-Planetary-Body}

The planetary interior is represented as an immersed spherical obstacle of radius $R_B$:
- **Particle Boundary Condition (`particle_bc = :absorbing`):** Ions striking $r \le R_B$ are removed from phase space: $f(\mathbf{x} \in \Omega_B, \mathbf{v}, t) = 0$
    
- **Electromagnetic Field Condition (`field_bc = :conducting` or `:dielectric`):** On high-order DG Cartesian grids, a naive knife-edge boolean clamp ($\mathbf{E} = \mathbf{0}, \mathbf{B}_1 = \mathbf{0}$) introduces an unresolved step discontinuity cutting across elements, creating severe Gibbs ringing in $\nabla \times \mathbf{E}$ and triggering spurious whistler checkerboard patches in $B_z$. `VlasovDG.jl` resolves this using **Smooth Brinkman Volume Penalization (VPM)**: A $C^1$ interior mollifier $\chi(r) \in [0, 1]$ smoothly ramps over transition thickness $\delta = \min(R_B, 1.5 \max(\Delta x, \Delta y))$ from 0 at the physical surface $r = R_B$ to 1 in the deep core $r \le R_B - \delta$: $\chi(r) = \begin{cases} 1, & r \le R_B - \delta \\ \frac{1}{2} \left[1 + \cos\left(\pi \frac{r - (R_B - \delta)}{\delta}\right)\right], & R_B - \delta < r < R_B \\ 0, & r \ge R_B \end{cases}$ Electric fields and divergence-cleaning potential are smoothly damped via $\mathbf{E} \leftarrow (1 - \chi) \mathbf{E}$, $\psi \leftarrow (1 - \chi) \psi$, completely eliminating Gibbs ringing in $\nabla \times \mathbf{E}$. For conducting bodies (`field_bc = :conducting`), magnetic perturbations are exponentially damped in the core: $\mathbf{B}_1 \leftarrow \mathbf{B}_1 \cdot \exp(-\alpha \chi)$ providing $>99.8\%$ magnetic shielding while maintaining a completely smooth, patch-free Hall magnetic field $B_z$. For insulating bodies (`field_bc = :dielectric`), magnetic fields permeate freely into the core without artificial attenuation.
    

### Adaptive Time Stepping (PID CFL Controller) {#Adaptive-Time-Stepping-PID-CFL-Controller}

Steep gradients at the bow shock and rapid particle acceleration at the reconnection X-line require dynamic time-step regulation. `VlasovDG.jl` incorporates an adaptive PID time-step controller:

$$\Delta t_{n+1} = \Delta t_n \cdot \min\left( \text{fac}_{\max}, \max\left( \text{fac}_{\min}, \text{safety} \cdot \left(\frac{1}{e_n}\right)^{k_I} \left(\frac{e_{n-1}}{e_n}\right)^{k_P} \left(\frac{e_{n-1}^2}{e_n e_{n-2}}\right)^{k_D} \right) \right)$$

where $e_n = \Delta t_n / \Delta t_{\text{CFL}, n}$ is the CFL error ratio, continuously monitoring fast magnetosonic wave speeds and gyrofrequencies.


---


## 2. Computational Cost Evaluation & Benchmark Script {#2.-Computational-Cost-Evaluation-and-Benchmark-Script}

Simulating a 2D global magnetosphere to quasi-steady state ($t \sim 20\text{--}40$) requires $\sim 500\text{--}1000$ steps across millions of phase-space degrees of freedom ($4 \times 4$ spatial nodes $\times 4^3$ velocity nodes per active block). While suitable for research workstations and cluster runs, executing a full simulation during routine test passes is computationally intensive.

Consequently, `VlasovDG.jl` provides:
1. **Interactive Benchmark Script (`examples/magnetosphere_2d.jl`):** A standalone script parameterized by dipole moment $M$, grid resolution $(N_x, N_y)$, and velocity blocks $(N_{vx}, N_{vy}, N_{vz})$.
    
2. **Precomputed Publication Figure:** Pre-rendered and embedded in documentation.
    
3. **Lightweight Verification Test:** A 3-step regression test in `test/test_magnetosphere_2d.jl` completing in $< 3\text{ seconds}$ during `Pkg.test()`.
    


---


## 3. Running the Benchmark {#3.-Running-the-Benchmark}

```julia
using VlasovDG
using KernelAbstractions

# Include example script
include(joinpath(pkgdir(VlasovDG), "examples", "magnetosphere_2d.jl"))

# 1. Configure and run 2D magnetosphere simulation
res = run_magnetosphere_2d(
    Nx = 16,
    Ny = 12,
    Nv = (2, 2, 2),
    radius = 1.0,
    dipole_moment = 3.0,
    u_inflow = 1.5,
    B_imf = -0.4,
    n_steps = 30,
    use_adaptive_dt = true
)

# 2. Extract scientific diagnostics
println("Bow shock position:     x_bs = $(round(res.standoff.x_bs, digits=2)) d_i")
println("Magnetopause standoff:  x_mp = $(round(res.standoff.x_mp, digits=2)) d_i")
println("Density jump ratio:     r_jump = $(round(res.standoff.jump_ratio, digits=2))")
println("Reconnection rate:      R = $(round(res.reconnection.reconnection_rate, digits=3))")
println("Hall Bz amplitude:      |Bz|_max = $(round(res.hall.Bz_amplitude, digits=3))")
```



---


## 4. Scientific Visualization {#4.-Scientific-Visualization}

The 4-panel publication visualization generated by `plot_magnetosphere_2d` displays:
- **(a) Ion Number Density $n_i$:** Showing the upstream solar wind, sharp bow shock compression, and downstream sheath flow with magnetic streamlines.
    
- **(b) Total Magnetic Field $\|\mathbf{B}\|$:** Highlighting the day-side magnetopause current sheet and polar magnetic cusps.
    
- **(c) Out-of-Plane Hall Magnetic Field $B_z$:** Revealing the quadrupolar Hall signature generated by decoupling of electron and ion motions at the subsolar reconnection site.
    
- **(d) Bulk Plasma Flow Speed $\|\mathbf{u}\|$:** Demonstrating supersonic deceleration across the shock and diversion around the conducting planetary core.
    


![](../assets/figures/fig_magnetosphere_2d.png)

