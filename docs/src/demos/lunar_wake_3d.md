# 3D Lunar Wake

When the supersonic solar wind hits an unmagnetized, absorbing body such as the Moon, the plasma
cannot flow through it: a deep **wake cavity** forms downstream, bounded by Mach-cone rarefaction
wings and refilled along the interplanetary magnetic field ($\mathbf{B}_{\text{IMF}}$) by ambipolar
ion expansion. Because the wake is carved by kinetic particle absorption at the lunar surface and
refilled by thermal streaming along $\mathbf{B}$, it is a sensitive benchmark for 3D3V kinetic ion
transport and deep-cavity Hall regularization.

---

## Physical setup

- **Obstacle:** a `SphericalObstacle` of radius $R_M = 1.0\,d_i$ at the origin with
  `particle_bc = :absorbing` and `field_bc = :dielectric` (incident ions are absorbed while
  magnetic flux convects through the unmagnetized body).
- **Plasma:** supersonic solar-wind inflow ($\mathbf{u}_{\text{sw}} = (1.2, 0, 0)$,
  $n_{\text{sw}} = 1.0$, $T_{\text{sw}} = 0.25$) carrying a transverse interplanetary magnetic field
  $\mathbf{B}_{\text{IMF}} = (0, 0.5, 0)$ along $+y$.
- **Domain & Phase 17 memory-reduced 3D3V discretization:**
  - Spatial grid: $N_x \times N_y \times N_z = 12 \times 8 \times 8$ elements on
    $[-4, 8] \times [-4, 4] \times [-4, 4]\,d_i^3$ with 4-point GLL spatial basis ($P_x = 4$) and
    open `DomainBoundaries3D` (`InflowBoundary` on `x_min`, `OutflowBoundary` on the other five faces).
  - Velocity grid: $N_v = (4, 4, 4)$ blocks on $[-4, 4]^3\,v_A^3$ with decoupled 2-point GLL
    velocity basis ($P_v = 2$) and dynamic block sparsity (`sparse = true`, $6{,}144$ active blocks
    out of $49{,}152$, $12.5\%$ occupancy).
  - Mixed precision & low-storage stepping: `FT = Float32` for 6D VDF arrays, `FTF = Float64` for
    electromagnetic fields, and `:lowstorage_rk2` time integration (`59.0 MiB` total RAM, $>85\times$
    smaller than a dense `Float64` `:ssprk3` allocation on the same grid).
- **Deep-cavity safety:** the Hall term uses the regularized weight
  $w = n/(n^2 + n_{\text{cutoff}}^2)$ alongside `n_floor = 0.08`, preventing division-by-zero
  electric field spikes inside the evacuated shadow cone. See
  [3D Space Physics & Obstacles](../space_physics_obstacles.md) §2.

---

## Running it

```bash
julia --project examples/lunar_wake_3d.jl
```

By default, `run_lunar_wake_3d(n_steps = 10, vtk_interval = 10)` initializes the 3D3V sparse
phase-space pool via exact 1D separable GLL moment matching on the active velocity blocks, steps
the coupled Vlasov-hybrid solver for 10 steps (`n_sub = 5`), and reports the memory footprint,
runtime, and central wake diamagnetic field compression:

```
3D3V Lunar Wake completed (10 steps):
  Grid: 12x8x8 spatial, Nv=(4, 4, 4), P=(4,2), active blocks: 6144 (12.5%)
  Memory footprint: 59.02 MiB | Setup: 1.56s | Stepping: 9.08s (907.7 ms/step)
  Peak wake magnetic field |B|_max: 0.745 (compression ratio |B|_max/B_0 = 1.49)
```

Smoke mode (for fast CI checks):

```bash
LINGXIAODG_EXAMPLE_STEPS=2 julia --project examples/lunar_wake_3d.jl
```

A zero-step synthetic reference state (`Nv = (1, 1, 1)`) also remains available via
`run_lunar_wake_3d(; relaxed = true, vtk_output = true, outdir = "wake_out")`.

---

## What to look for

| Observable | Expected |
| :--- | :--- |
| Central wake density $n(x, 0, 0)$ | Deep optical shadow immediately behind the Moon ($x \approx R_M$), gradually refilling downstream |
| Central diamagnetic field $|\mathbf{B}| / B_0$ | Enhanced up to $\approx 1.3\text{–}1.5\,B_0$ along the wake axis to balance the missing thermal plasma pressure, flanked by expansion-fan rarefaction wings |
| Transverse cross-wake profiles $n(y)$ | U-shaped density trough widening along the Mach cone ($y = \pm(R_M + x / M_A)$) with compression shoulders |
| Ambipolar inflow $u_y(y)$ | Antisymmetric converging flow ($u_y > 0$ for $y < 0$, $u_y < 0$ for $y > 0$) streaming inward along $\mathbf{B}_{\text{IMF}} \parallel \hat{\mathbf{y}}$ |

---

## Verification

![3D lunar wake cavity](../assets/figures/fig_lunar_wake_3d.png)

*Figure 1: 3D3V lunar wake benchmark after 10 coupled hybrid steps on a $12 \times 8 \times 8 \times 4^3$
sparse grid ($59\text{ MiB}$ RAM) — (a) equatorial $(z=0)$ density cut showing the evacuated wake
cavity, Mach-cone rarefaction boundaries (dashed white lines), and ambipolar inflow streamlines,
(b) equatorial $(z=0)$ normalized magnetic field magnitude $|\mathbf{B}|/B_0$ showing central
diamagnetic compression and rarefaction wings along IMF lines, (c) 1D central-axis profiles
$(y=0, z=0)$ of density, magnetic field, and axial speed across the lunar shadow, and (d) transverse
cross-wake density profiles at near ($x = 1.7\,d_i$), mid ($x = 4.0\,d_i$), and far ($x = 6.3\,d_i$)
downstream distances alongside the converging ambipolar inflow $u_y(y)$.*

Gates: `test/test_3d_boundaries.jl` covers the absorbing/dielectric pair on all six faces,
`test/test_obstacles.jl` asserts that particle absorption and field masking agree node by node, and
`test/test_mini_magnetosphere.jl` verifies the Phase 17 memory-reduced 3D3V lunar wake execution.
