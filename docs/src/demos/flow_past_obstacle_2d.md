# Demo 4: 2D Supersonic Plasma Flow Past Obstacle

This tutorial demonstrates 2D3V kinetic hybrid modeling of supersonic magnetized plasma flowing past an absorbing cylindrical obstacle in `VlasovDG.jl`. 

This setup models canonical solar wind interactions with unmagnetized celestial bodies (such as the Moon, asteroids, or comets). As supersonic plasma impacts the obstacle, ions are absorbed on the dayside, creating an expansive, rarefied plasma wake on the nightside with ambipolar electric field acceleration and magnetic field pile-up.

---

## 1. Physical Formulation & Obstacle Coupling

We model a 2D spatial domain $(x, y) \in [-4.0, 4.0] \times [-3.0, 3.0]\,d_i$ with 3D velocity space $(v_x, v_y, v_z)$.

A solid cylindrical obstacle of radius $R_{\text{obs}} = 1.0\,d_i$ is centered at $(x_c, y_c) = (0, 0)$:

$$\Omega_{\text{obs}} = \left\{ (x, y) \;\middle|\; \sqrt{x^2 + y^2} \le R_{\text{obs}} \right\}$$

### Inflow Conditions & Field Equations
- **Inflow Plasma:** Supersonic drift velocity $u_x = 1.5\,v_A$, density $n_0 = 1.0$, thermal speed $v_{\text{th}} = 0.5$.
- **Interplanetary Magnetic Field (IMF):** $\mathbf{B}_0 = (0, 0, B_0)$ with $B_0 = 1.0$.
- **Obstacle Boundary Condition:** Solid dielectric body absorbing incident ions:
  $$f(\mathbf{x} \in \Omega_{\text{obs}}, \mathbf{v}, t) = 0$$
- **Hall Field Regularization:** In low-density wake and interior obstacle regions, the Hall term $\frac{1}{n e} \mathbf{J} \times \mathbf{B}$ is smoothly regularized:
  $$\mathbf{E}_{\text{Hall}} = \frac{n}{n^2 + n_{\text{floor}}} (\mathbf{J} \times \mathbf{B})$$
  ensuring vacuum stability without artificial singular electric field spikes.

---

## 2. Simulation Setup

We configure the 2D3V simulation with embedded `CircularObstacle2D`:

```julia
using VlasovDG
using KernelAbstractions

# Physical parameters
R_obs = 1.0
u_inflow = 1.5
vth = 0.5
B0 = 1.0

# 1. Initialize 2D3V Simulation struct
sim = Simulation(CPU();
    dim = 2,
    Nx = (16, 12),
    Nv = (6, 6, 4),
    x_bounds = ((-4.0, 4.0), (-3.0, 3.0)),
    v_bounds = ((-3.0, 3.0), (-2.0, 2.0), (-1.5, 1.5)),
    stepper = :ssp_rk3,
    cfl = 0.35,
    FT = Float64,
    FTF = Float64,
    qm = 1.0,
    periodic_x = false,
    periodic_y = true
)

# 2. Attach circular obstacle
obs = CircularObstacle2D(0.0, 0.0, R_obs)
sim.metadata["obstacle"] = obs

# 3. Impose background magnetic field Bz = B0
sim.fields.Bz .= B0
sim.fields.Bx .= 0.0
sim.fields.By .= 0.0

# 4. Initialize drifting Maxwellian plasma outside obstacle
grid, basis, pool, mgr = sim.grid, sim.basis, sim.pool, sim.mgr
ξ = basis.ξ
dx, dy = grid.dx, grid.dy
xmin, ymin = grid.xmin, grid.ymin
dv, vmin = grid.dv, grid.vmin

for b in 1:mgr.n_active
    ix = pool.block_coords[1, b]
    iy = pool.block_coords[2, b]
    for αy in 1:4
        y = ymin + (iy - 1) * dy + 0.5 * (ξ[αy] + 1.0) * dy
        for αx in 1:4
            x = xmin + (ix - 1) * dx + 0.5 * (ξ[αx] + 1.0) * dx
            in_obs = (x^2 + y^2) <= R_obs^2

            for δ in 1:4
                vz = vmin[3] + (pool.block_coords[5, b] - 1) * dv[3] + 0.5 * (ξ[δ] + 1.0) * dv[3]
                for γ in 1:4
                    vy = vmin[2] + (pool.block_coords[4, b] - 1) * dv[2] + 0.5 * (ξ[γ] + 1.0) * dv[2]
                    for β in 1:4
                        vx = vmin[1] + (pool.block_coords[3, b] - 1) * dv[1] + 0.5 * (ξ[β] + 1.0) * dv[1]
                        f_val = in_obs ? 0.0 : exp(-((vx - u_inflow)^2 + vy^2 + vz^2) / (2.0 * vth^2)) / ((2π * vth^2)^1.5)
                        pool.f[β, γ, δ, αx, αy, b] = f_val
                    end
                end
            end
        end
    end
end
```

---

## 3. Running Time Integration & TimerOutputs Profiling

Advance the 2D3V coupled hybrid solver using `run_simulation!`:

```julia
# Advance supersonic flow past obstacle
run_simulation!(sim; tspan = (0.0, 0.015), dt = 0.003, verbose = false)

# Print fine-grained execution profile
print_timer(stdout, sim.timer)
```

The `TimerOutputs.jl` breakdown reveals the cost distribution across 2D3V phase-space kernels:

```text
 ──────────────────────────────────────────────────────────────────────────────────
 Section                   ncalls    time    %tot     avg     alloc    %tot     avg
 ──────────────────────────────────────────────────────────────────────────────────
 Vlasov DG RHS                 14   853ms   55.8%  60.9ms   63.4MiB   36.5% 4.53MiB
 Positivity Limiter            14   380ms   24.8%  27.1ms   32.3MiB   18.6% 2.31MiB
 Moment Reductions             21   277ms   18.1%  13.2ms   48.2MiB   27.8% 2.30MiB
 Faraday Subcycling            14  12.3ms    0.8%   881μs   28.5MiB   16.4% 2.04MiB
 Boundary Conditions           21  4.23ms    0.3%   201μs         ∅       ∅       ∅
 Obstacle Masking              21  1.32ms    0.1%  62.7μs         ∅       ∅       ∅
 Field Solver (Ohm's Law)      21  1.02ms    0.1%  48.8μs   1.24MiB    0.7% 60.5KiB
 ──────────────────────────────────────────────────────────────────────────────────
```

---

## 4. Visualizing Wake & Cavity Dynamics with CairoMakie

We plot the 2D plasma density $n(x, y)$, magnetic field magnitude $|\mathbf{B}|(x, y)$, and a 1D cutline profile along the center line $y = 0$:

![2D Supersonic Flow Past Obstacle](../assets/figures/fig_demo_obstacle_2d.png)

*Figure 4: 2D supersonic plasma flow past an absorbing cylindrical obstacle. (a) 2D plasma density heatmap $n(x, y)/n_0$ with black obstacle interior and wake cavity. (b) Magnetic field magnitude $|\mathbf{B}|(x, y)/B_0$ exhibiting day-side compression and night-side refraction. (c) Center-line cutline profile across the obstacle ($y = 0$) showing sharp plasma depletion inside the obstacle core ($|x| \le R_{\text{obs}}$).*

---

## 5. Summary & Key Takeaways

1. **Embedded Dielectric Boundaries:** Absorption inside the obstacle core is enforced cleanly by the obstacle masking stage without grid distortion.
2. **Vacuum Regularization:** Smooth Hall weight $w_{\text{hall}} = \frac{n}{n^2 + n_{\text{floor}}}$ prevents numerical breakdown in depleted plasma cavities.
3. **Reproducibility:** Run directly with `julia examples/demo_flow_past_obstacle_2d.jl`.
