# 3D Mini-Magnetosphere

A magnetized planet embedded in a supersonic solar wind forms a magnetosphere: a dayside
**magnetopause** where the dipole field pressure balances the ram pressure, a bow shock upstream, and
an elongated magnetotail downstream. This is the most complete end-to-end test in the package — it
exercises field splitting, directional boundaries, an immersed obstacle and 3D3V kinetics at once.

---

## Physical setup

- **Background field** $\mathbf B_0(\mathbf x)$ from a `DipoleField`, split from the perturbation
  $\mathbf B_1(\mathbf x, t)$ so that $\nabla\cdot\mathbf B_0 = 0$ is exact by construction and only
  $\mathbf B_1$ needs GLM cleaning. See
  [3D Space Physics & Obstacles](../space_physics_obstacles.md).
- **Obstacle:** an absorbing `SphericalObstacle` of radius $R_{obs} = 1$ at the origin, standing in
  for the planet.
- **Boundaries:** `InflowBoundary` upstream with the solar-wind Maxwellian and
  $\mathbf B_{1,\text{ext}}$; `OutflowBoundary` on the other five faces.
- **Plasma:** $u_{sw} = 1.2$, $n_{sw} = 1$, weak IMF; the dipole moment is chosen so the standoff
  distance falls inside the domain.

---

## Running it

```bash
julia --project examples/mini_magnetosphere_3d.jl
```

The script prints, per step, the density range and the maximum total field
$\lvert \mathbf B_0 + \mathbf B_1\rvert$:

```
Step 1: t = 0.005, dt = 0.005, n ∈ [n_min, n_max], |B_tot|_max = ...
```

`|B_tot|_max` should exceed the dipole field alone near the dayside — that is the compression at the
magnetopause.

As with the other 3D benchmarks, `n_steps = 2` is the default: the point is a reproducible, fast
smoke run. For a figure-quality state use the reference path:

```julia
include("examples/mini_magnetosphere_3d.jl")
run_mini_magnetosphere_3d(; relaxed = true, vtk_output = true, outdir = "mag_out")
```

Smoke mode:

```bash
VLASOVDG_EXAMPLE_STEPS=2 julia --project examples/mini_magnetosphere_3d.jl
```

---

## What to look for

| Observable | Expected |
| :--- | :--- |
| Dayside field compression | $\lvert\mathbf B_0+\mathbf B_1\rvert$ peaks just upstream of the obstacle |
| Magnetopause standoff | set by pressure balance; `compute_magnetosphere_standoff` returns the distance |
| Tail | stretched field lines and a depleted density channel downstream |
| Density | positive everywhere; the obstacle interior is masked, not merely low-density |

`compute_magnetosphere_standoff` and `compute_reconnection_rate` are the two diagnostics that turn
this benchmark into a quantitative comparison rather than a picture.

---

## Verification

![3D mini-magnetosphere](../assets/figures/fig_mini_magnetosphere_3d.png)

*Figure 1: 3D mini-magnetosphere — midplane density with the obstacle cavity (left), the density
profile along the stagnation line showing the bow compression and standoff (top right), and the total
field magnitude showing dayside dipole compression (bottom right).*

Gates: `test/test_mini_magnetosphere.jl` asserts the standoff and that the field stays finite through
the magnetopause; `test/test_field_splitting.jl` guarantees that the split does not disturb a uniform
background.
