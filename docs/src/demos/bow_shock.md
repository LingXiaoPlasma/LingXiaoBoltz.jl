# 2D Collisionless Bow Shock

A supercritical quasi-perpendicular collisionless shock is one of the few places where ion kinetics
cannot be replaced by a fluid closure: the shock is supported by **ion reflection** at the
cross-shock potential, and the downstream state is populated by gyro-phase-bunched crescent
distributions that no Maxwellian can reproduce.

`LingXiaoBoltz.jl` runs this configuration in 2D3V with a hybrid ion/fluid-electron model, so the
reflected population and the transverse rippling of the shock front are resolved without particle
noise.

---

## Physical setup

- **Upstream flow** along $x$ with Alfvén Mach number $M_A = 3$ and a transverse guide field
  $\mathbf B_0 = B_0 \hat{\mathbf y}$, giving a quasi-perpendicular geometry.
- **Inflow/outflow buffers.** The first and last spatial blocks are pinned to their initial
  distributions every step, so the shock never sees the domain edge. This is cheaper and more robust
  than an open boundary for a shock that is still forming.
- **Hybrid closure.** Electrons are a massless neutralizing fluid; ions are kinetic.

The `shock_profile = true` switch in `setup_bow_shock` seeds a two-state (upstream/downstream)
profile so that the shock forms within a short run instead of waiting for a piston to steepen.

---

## Running it

```bash
julia --project examples/bow_shock.jl
```

The script writes `shock_fields_*.vtr` and `shock_vdf_*.vtr` into `shock_output/` every
`vtk_interval` steps, and prints the density contrast and peak $B_y$ as it goes:

```
Step   10 | t = 0.05   | dt = 0.005 | n_max/n_min = ... | By_max = ...
```

Open the `.vtr` files in ParaView, or use the programmatic readers described in
[Visualization & I/O](../visualization.md).

To run a shorter check, set the step count:

```bash
LINGXIAOBOLTZ_EXAMPLE_STEPS=2 julia --project examples/bow_shock.jl
```

---

## What to look for

| Observable | Expected |
| :--- | :--- |
| Density jump $n_{\text{down}}/n_{\text{up}}$ | above the MHD Rankine–Hugoniot value, because reflected ions carry part of the momentum flux |
| Peak $B_y$ | compressed by the same factor as the density, then modulated by rippling |
| Downstream VDF | gyro-phase-bunched crescents, not a Maxwellian |
| Shock front | transverse ripples growing from the initially flat front |

The last two are the reason to use a kinetic ion solver at all: both are invisible to a fluid model
and both are asserted in `test/test_bow_shock.jl`.

---

## Verification

![2D collisionless bow shock](../assets/figures/fig_bow_shock_2d.png)

*Figure 1: Ion density and transverse magnetic field of the 2D collisionless bow shock. The
downstream region shows the characteristic rippled front, and the extracted VDFs show the
gyro-phase-bunched crescent population produced by shock-drift acceleration.*

Gate: `test/test_bow_shock.jl` asserts the density contrast, the crescent signature and that the run
stays finite under the pinned inflow/outflow buffers.
