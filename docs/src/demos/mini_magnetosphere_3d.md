# 3D Mini-Magnetosphere

A magnetized planet embedded in a supersonic solar wind forms a magnetosphere: a dayside
**magnetopause** where the dipole field pressure balances the solar-wind ram pressure, an upstream
**bow shock** bounding the compressed magnetosheath, polar cusps, and an elongated nightside
magnetotail. This is the most complete end-to-end 3D3V benchmark in the package — exercising
magnetic field splitting ($\mathbf{B}_0 + \mathbf{B}_1$), directional inflow/outflow boundaries, an
immersed conducting obstacle, and 6D phase-space kinetics simultaneously.

---

## Physical setup

- **Background field** $\mathbf{B}_0(\mathbf{x})$ from a `DipoleField` ($\mathbf{M} = (0, 0, -5)$),
  screened inside the conducting planet ($r \le R_{\text{obs}} = 1.0\,d_i$) and split from the
  dynamic perturbation $\mathbf{B}_1(\mathbf{x}, t)$ so that $\nabla\cdot\mathbf{B}_0 = 0$ and
  $\nabla\times\mathbf{B}_0 = 0$ hold analytically outside the core and only $\mathbf{B}_1$ enters
  $\mathbf{J}_1 = \nabla\times\mathbf{B}_1$ and GLM divergence cleaning. See
  [3D Space Physics & Obstacles](../space_physics_obstacles.md).
- **Obstacle:** an absorbing, conducting `SphericalObstacle` of radius $R_{\text{obs}} = 1.0\,d_i$
  at the origin (`particle_bc = :absorbing`, `field_bc = :conducting`).
- **Boundaries:** `InflowBoundary` upstream on `x_min` with supersonic solar-wind Maxwellian
  ($n_{\text{sw}} = 1.0$, $\mathbf{u}_{\text{sw}} = (1.5, 0, 0)$, $T_{\text{sw}} = 0.2$) and
  southward IMF $\mathbf{B}_{1,\text{ext}} = (0, 0, -0.2)$; `OutflowBoundary` on the remaining five
  faces.
- **Phase 17 memory-reduced 3D3V discretization:**
  - Spatial grid: $N_x \times N_y \times N_z = 12 \times 8 \times 8$ elements on
    $[-5, 5]^3\,d_i^3$ with 4-point GLL spatial basis ($P_x = 4$).
  - Velocity grid: $N_v = (4, 4, 4)$ blocks on $[-4, 4]^3\,v_A^3$ with decoupled 2-point GLL
    velocity basis ($P_v = 2$, $8\times$ per-block reduction vs $P_v = 4$) and dynamic block
    sparsity (`sparse = true`, $6{,}144$ active blocks out of $49{,}152$, $12.5\%$ occupancy).
  - Mixed precision & low-storage stepping: `FT = Float32` for 6D VDF arrays, `FTF = Float64` for
    electromagnetic fields, and 2-register `:lowstorage_rk2` time integration (`pool.rhs` omitted),
    plus compact face-proportional boundary ghost buffers.

| Configuration ($12 \times 8 \times 8 \times 4^3$) | Active Blocks | VDF + Field RAM | Setup Time | Step Cost (CPU) |
| :--- | :---: | :---: | :---: | :---: |
| Dense `Float64`, `P=(4,4)`, `:ssprk3` + volume ghosts | $49{,}152$ ($100\%$) | $\approx 5.28\text{ GiB}$ | — | — |
| **Phase 17 Default (`Float32`/`Float64`, `P=(4,2)`, `:lowstorage_rk2`, `sparse=true`)** | **$6{,}144$ ($12.5\%$)** | **$59.0\text{ MiB}$** | **$\approx 1.2\text{ s}$** | **$\approx 540\text{ ms/step}$** |

---

## Running it

```bash
julia --project examples/mini_magnetosphere_3d.jl
```

By default, `run_mini_magnetosphere_3d(n_steps = 10, vtk_interval = 10)` initializes the 3D3V
block-sparse phase-space pool via exact 1D separable GLL moment matching on the active velocity
blocks, advances 10 coupled Vlasov-hybrid steps with `n_sub = 5` Faraday subcycles, and prints the
memory footprint, timing, and quantitative 3D magnetosphere diagnostics:

```
3D3V Mini-Magnetosphere completed (10 steps):
  Grid: 12x8x8 spatial, Nv=(4, 4, 4), P=(4,2), active blocks: 6144 (12.5%)
  Memory footprint: 59.02 MiB | Setup: 1.31s | Stepping: 5.39s (538.8 ms/step)
  Bow shock x_bs: -3.22 d_i | Magnetopause standoff R_mp: 2.18 d_i | Jump ratio: 1.74 | Recon rate: 0.067
```

Smoke mode (for fast CI checks):

```bash
LINGXIAODG_EXAMPLE_STEPS=2 julia --project examples/mini_magnetosphere_3d.jl
```

A zero-step synthetic reference state (`Nv = (1, 1, 1)`) also remains available via
`run_mini_magnetosphere_3d(; relaxed = true, vtk_output = true, outdir = "mag_out")`.

---

## What to look for

| Observable | Expected |
| :--- | :--- |
| Bow shock & magnetosheath | Steep density jump at $x_{\text{bs}} \approx -3.2\,d_i$ (`jump_ratio > 1.7`) with decelerated, diverted sheath flow |
| Magnetopause standoff | $B_z$ sign reversal from southward IMF ($B_z < 0$) to northward planetary dipole ($B_z > 0$) at $R_{\text{mp}} \approx 2.18\,d_i$ |
| Dayside reconnection & cusps | Non-ideal reconnection electric field $E_y^* / (v_A B_0) \approx 0.07$ at the subsolar magnetopause and indented polar cusps in the $(x, z)$ plane |
| Density positivity & core screening | Strictly non-negative $f \ge 0$ everywhere; obstacle interior ($r \le 1.0\,d_i$) is evacuated and screened |

`compute_magnetosphere_standoff`, `compute_reconnection_rate`, and `compute_hall_quadrupole`
operate directly on 3D `HybridFields3D` and `PhaseGrid3D3V`.

---

## Verification

![3D mini-magnetosphere](../assets/figures/fig_mini_magnetosphere_3d.png)

*Figure 1: 3D3V mini-magnetosphere after 10 coupled hybrid steps on a $12 \times 8 \times 8 \times 4^3$
sparse grid ($59\text{ MiB}$ RAM) — (a) meridional $(y=0)$ density cut with draped and reconnected
magnetic field lines, (b) equatorial $(z=0)$ total magnetic field magnitude $|\mathbf{B}_{\text{tot}}|$
and diverted solar-wind flow streamlines, (c) 1D subsolar stagnation-line profiles $(y=0, z=0)$
showing the bow shock ($x \approx -3.45\,d_i$) and magnetopause standoff ($x \approx -2.18\,d_i$),
and (d) meridional $(y=0)$ $|\mathbf{B}_{\text{tot}}|$ cut highlighting dayside compression and
polar cusps.*

Gates: `test/test_mini_magnetosphere.jl` verifies the Phase 17 memory-reduced 3D3V setup, active
block ratio, memory footprint, bow-shock/magnetopause standoff distance, and positivity;
`test/test_field_splitting.jl` guarantees that the $\mathbf{B}_0 + \mathbf{B}_1$ split preserves a
curl-free background.
