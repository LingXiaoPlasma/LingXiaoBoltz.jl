---
---

# CFL Alleviation & Steppers {#CFL-Alleviation-and-Steppers}

In magnetized kinetic plasma simulations, explicit time steps are severely constrained by the ion gyrofrequency acting on energetic velocity-space tails:

$$\Delta t \le \frac{C_{\text{CFL}}}{2p+1} \frac{\Delta v}{\Omega_{ci} v_{\max}}$$

When resolving diffuse shock foreshocks or magnetic reconnection outflows where $v_{\max} \sim 6\text{--}8\,v_A$, this condition forces an extremely small time step on the entire phase-space grid. `VlasovDG.jl` provides two specialized algorithmic strategies to lift this bottleneck.


---


## 1. Velocity-Space Multi-Rate Local Time Stepping (LTS) {#1.-Velocity-Space-Multi-Rate-Local-Time-Stepping-LTS}

### Physical Rationale {#Physical-Rationale}

Over $85\%$ of phase-space degrees of freedom reside in the thermal core ($v \le 1.5\,v_A$), where acceleration $a_\perp = \Omega_{ci} v_\perp$ is small. Subcycling the entire phase space is computationally wasteful.

### Shell Classification {#Shell-Classification}

`VlasovDG.jl` dynamically classifies velocity blocks into concentric shells:

```text
               Shell 3: Tail (r_v > 3.5 v_A) -> 4 Substeps (Δt / 4)
           +-------------------------------------------------------+
           |   Shell 2: Intermediate (1.5 < r_v ≤ 3.5) -> 2 Substeps|
           |   +-----------------------------------------------+   |
           |   |      Shell 1: Core (r_v ≤ 1.5 v_A)            |   |
           |   |      1 Macro Step (Δt)                        |   |
           |   |                                               |   |
           |   +-----------------------------------------------+   |
           +-------------------------------------------------------+
```


```julia
using VlasovDG

# Classify blocks into shells based on velocity magnitude
shells = classify_velocity_shells(pool, grid; r_core = 1.5, r_inter = 3.5)

println("Core blocks: ", length(shells.core_blocks))
println("Intermediate blocks: ", length(shells.inter_blocks))
println("Tail blocks: ", length(shells.tail_blocks))
```


### Multi-Rate Integration {#Multi-Rate-Integration}

Evolve the system using the multi-rate hybrid stepper:

```julia
lts_hybrid_step_1d!(
    pool, fields, basis, grid, shells, dt;
    N_sub_fields = 4,
    gamma_e = 5/3,
    T_e = 0.5,
    eta = 0.0
)
```


Numerical fluxes across shell boundary interfaces are accumulated in dedicated flux buffers during subcycling, guaranteeing **mass conservation to $< 10^{-6}$** while delivering a **$3\times\text{--}5\times$ speedup** in overall runtime.


---


## 2. Exact Boris Rotational Operator Splitting {#2.-Exact-Boris-Rotational-Operator-Splitting}

### Operator Splitting Formulation {#Operator-Splitting-Formulation}

Under pure magnetic Lorentz force, ion velocity trajectories are exact rigid-body circular rotations in velocity space. We decompose the Vlasov operator into:

$$\frac{\partial f}{\partial t} = \mathcal{L}_{\text{adv}}(f) + \mathcal{L}_{\text{rot}}(f)$$

where:
- 
    $$\mathcal{L}_{\text{adv}}(f) = -\mathbf{v} \cdot \nabla_{\mathbf{x}} f - \frac{q_i}{m_i} \mathbf{E} \cdot \nabla_{\mathbf{v}} f$$
    (Spatial advection + Electrostatic acceleration).
    
- 
    $$\mathcal{L}_{\text{rot}}(f) = -\frac{q_i}{m_i} (\mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f$$
    (Pure cyclotron rotation).
    

We integrate the system using second-order Strang splitting: $\mathcal{S}_{\Delta t} = \mathcal{R}_{\Delta t / 2} \circ \mathcal{A}_{\Delta t} \circ \mathcal{R}_{\Delta t / 2}$

### Analytical Rodrigues Velocity Map {#Analytical-Rodrigues-Velocity-Map}

The rotation operator $\mathcal{R}_{\Delta t / 2}$ maps the velocity coordinate of each GLL node analytically:

$$\mathbf{v}(t + \Delta t) = \mathbf{v} \cos\theta + (\hat{\mathbf{b}} \times \mathbf{v}) \sin\theta + \hat{\mathbf{b}} (\hat{\mathbf{b}} \cdot \mathbf{v})(1 - \cos\theta)$$

where: $\theta = \Omega_{ci}(\mathbf{x}) \Delta t, \qquad \hat{\mathbf{b}} = \frac{\mathbf{B}(\mathbf{x})}{\|\mathbf{B}(\mathbf{x})\|}$

The rotated distribution is projected back onto the GLL velocity nodes via degree-3 Lagrange polynomial interpolation:

```julia
# Execute second-order Boris Strang split step
boris_strang_step_1d!(
    pool, fields, basis, grid, dt;
    cfl = 0.4,
    gamma_e = 5/3,
    T_e = 0.5,
    eta = 0.0
)
```


### Super-CFL Stability {#Super-CFL-Stability}

Because the circular cyclotron rotation is solved analytically rather than through explicit polynomial differentiation, **$\Omega_{ci}$ is completely decoupled from the numerical CFL limit**. The simulation remains unconditionally stable at time steps **$5\times\text{--}10\times$ larger** than the standard explicit CFL limit.
