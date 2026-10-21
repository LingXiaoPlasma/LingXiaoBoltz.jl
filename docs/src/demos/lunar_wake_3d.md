# 3D Lunar Wake

When the supersonic solar wind hits an unmagnetized, absorbing body such as the Moon, the plasma
cannot flow through it: a deep **wake cavity** forms downstream, bounded by rarefaction fronts and
refilled along the magnetic field by ambipolar expansion. The wake is a kinetic structure — the
cavity is carved by particle absorption, not by a pressure gradient — so it is a natural test for a
3D kinetic ion solver.

---

## Physical setup

- **Obstacle:** a `SphericalObstacle` with `particle_bc = :absorbing` and `field_bc = :dielectric`,
  i.e. ions hitting the body are removed and the field is left free rather than pinned.
- **Plasma:** supersonic inflow ($u_{sw} = 1.2$) with an interplanetary field $\mathbf B_{IMF}$
  transverse to the flow.
- **Domain:** 3D3V, with directional boundaries from `DomainBoundaries3D` — inflow upstream, outflow
  downstream and on the sides.
- **Deep-cavity safety:** the Hall term uses the regularized weight
  $w = n/(n^2 + n_{\text{cutoff}}^2)$, so the near-zero density inside the cavity does not produce an
  anomalous electric field spike. See
  [3D Space Physics & Obstacles](../space_physics_obstacles.md) §2.

---

## Running it

```bash
julia --project examples/lunar_wake_3d.jl
```

`n_steps = 2` is the default because the diagnostic value is in the *shape* of the cavity, which
establishes itself quickly at this resolution; a production run needs a much larger domain and many
more steps. The `relaxed = true` path generates a pre-computed reference solution instead of stepping:

```julia
include("examples/lunar_wake_3d.jl")
run_lunar_wake_3d(; relaxed = true, vtk_output = true, outdir = "wake_out")
```

Smoke mode:

```bash
VLASOVDG_EXAMPLE_STEPS=2 julia --project examples/lunar_wake_3d.jl
```

---

## What to look for

| Observable | Expected |
| :--- | :--- |
| Density on the downstream axis | deep depletion, refilling with distance from the body |
| Cross-wake profile at fixed $x$ | a cavity flanked by compressed rarefaction fronts |
| Density floor | stays positive; no negative values even in the deepest part of the wake |
| Wake refilling direction | along $\mathbf B$, not across it |

---

## Verification

![3D lunar wake cavity](../assets/figures/fig_lunar_wake_3d.png)

*Figure 1: 3D lunar wake benchmark — midplane density depletion downstream of the absorbing sphere
(left), central-axis wake profile showing the cavity refilling (top right), and cross-wake profile
across the cavity flanks (bottom right).*

Gates: `test/test_3d_boundaries.jl` covers the absorbing/dielectric pair on all six faces, and
`test/test_obstacles.jl` asserts that the mask and the field pinning agree node by node. Together
they are what keeps this benchmark from producing an unphysical negative density in the cavity.
