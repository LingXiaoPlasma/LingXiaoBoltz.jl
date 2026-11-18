# Multi-Species Plasmas

A multi-species run replaces the single ion pool with one pool per species and derives the field
moments from all of them. The physics that makes this non-trivial is that **two different average
velocities** appear in the equations, and using one where the other belongs is a real error — not a
discretisation detail. The derivation is in
[Mathematical Formulation](mathematical_formulation.md) §3.0.

> [!IMPORTANT]
> **Experimental (`exp`):** `LingXiaoDG.MultiSpecies` is a standalone submodule outside
> `Simulation` / `step!`, and its symbols are not exported from top-level `LingXiaoDG`. Import them
> explicitly with `using LingXiaoDG.MultiSpecies`. Multi-species entry points accept any `GLLBasis{P}`
> (tested across `P ∈ {2,3,4,5}` in `test/test_multispecies_3d.jl`; see the
> [Support Matrix](support_matrix.md) §1).

## 1. Species

```julia
struct IonSpecies{FT}
    name::Symbol
    qm::FT       # charge-to-mass ratio
    charge::FT   # Z, in units of e
    mass::FT     # m, in units of the proton mass
end
```

Three are provided, and a custom one is a constructor call:

```julia
Proton()            # qm = 1.0,  Z = 1.0, m = 1.0
Alpha()             # qm = 0.5,  Z = 2.0, m = 4.0
Oxygen()            # qm = 1/16, Z = 1.0, m = 16.0

IonSpecies(:helium3, 1/3, 2.0, 3.0)   # name, qm, Z, m
```

`qm` must be consistent with `charge / mass`; it is stored separately because the kernels use the
charge-to-mass ratio directly.

## 2. Building a state

Each species owns a phase-space pool, a block manager, and its own moment arrays; the shared
`HybridFields` hold the composite fields.

```julia
using LingXiaoDG, LingXiaoDG.MultiSpecies

grid, pool_h, fields, mgr_h = create_dense_grid_3d3v(
    CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
    x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
)
_, pool_o, _, mgr_o = create_dense_grid_3d3v(
    CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
    x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    qm = Oxygen().charge / Oxygen().mass
)

fh = allocate_fields_3d(CPU(), 2, 2, 2)
fo = allocate_fields_3d(CPU(), 2, 2, 2)

state = MultiSpeciesState3D(
    [Proton(), Oxygen()], [pool_h, pool_o], [mgr_h, mgr_o],
    [fh.n, fo.n], [fh.ux, fo.ux], [fh.uy, fo.uy], [fh.uz, fo.uz]
)
```

`MultiSpeciesState1D` and `MultiSpeciesState2D` take the same seven arguments. The per-species
moment arrays (`n_s`, `ux_s`, …) are what the composite reduction reads.

## 3. The two velocities

This is the part to get right:

| Symbol | Definition | Where it enters |
| :--- | :--- | :--- |
| `fields.ux/uy/uz` | $\dfrac{\sum_s Z_s n_s \mathbf u_s}{\sum_s Z_s n_s}$ — **charge-weighted**, the current-carrying velocity | Hall term $(\nabla\times\mathbf B)\times\mathbf B/(\mu_0 e n_e)$ |
| `u_bulk` | $\dfrac{\sum_s m_s n_s \mathbf u_s}{\sum_s m_s n_s}$ — **mass-weighted** | motional term $-\mathbf u\times\mathbf B$ |

The composite density is $\sum_s Z_s n_s$ (charge-weighted), which is what a quasi-neutral
electron fluid must neutralise.

For a single species both reduce to the same vector, which is why single-species results are
unchanged by the multi-species code path. For a mixture they can differ by an order of magnitude:

```julia
ubulk = (similar(fields.n), similar(fields.n), similar(fields.n))
compute_multispecies_moments_3d!(fields, state, MS_BASIS, grid; ubulk = ubulk)

i = CartesianIndex(2, 2, 2, 1, 1, 1)
fields.ux[i]    # 0.536  (charge-weighted: Hall term)
ubulk[1][i]     # 0.068  (mass-weighted: motional term)   → ratio 7.9
```

(`examples/demo_multispecies_3d.jl` reproduces this for H⁺ drifting through stationary O⁺:
$u_c = 0.5$, $u_m = 1/17$, ratio 8.5 in the analytic limit.) Using `fields.ux` in the motional term
would overestimate the convection of the magnetic field by roughly an order of magnitude for a
heavy-ion mixture.

![Charge-weighted Hall velocity versus mass-weighted motional velocity for an H+/O+ mixture](assets/figures/fig_multispecies_velocities.png)

*Figure 1: `examples/demo_multispecies_3d.jl` showing why a multi-species plasma has two distinct bulk velocities. (a) In a 50/50 mixture of drifting light $\mathrm{H}^+$ ($m = 1, u_x = 1$) and stationary heavy $\mathrm{O}^+$ ($m = 16, u_x = 0$), the charge-weighted Hall velocity ($u_c = 0.536$, entering $\mathbf{J}\times\mathbf{B}/(en_e)$) sits midway between the species, whereas the mass-weighted motional velocity ($u_m = 0.068$, entering $-\mathbf{u}_m\times\mathbf{B}$) is anchored near the heavy $\mathrm{O}^+$ core — a $7.86\times$ separation. (b) Parametric sweep over the oxygen number fraction $f(\mathrm{O}^+) = n_{\mathrm{O}^+}/n_{\text{tot}}$ comparing exact analytic mixture curves against 3D3V DG-GLL moment integrations.*

## 4. Stepping

```julia
step_multispecies_3d!(
    state, fields, MS_BASIS, grid, dt;
    N_sub_fields    = 4,
    T_e             = 0.5,
    eta             = 0.0,
    electron_model  = :isothermal,
    coulomb         = nothing,      # CoulombCollisionOperator or nothing
    coulomb_ws      = nothing,      # reuse a CoulombWorkspace
    bcs             = DomainBoundaries3D(),
    use_limiter     = true
)
```

The 1D and 2D twins (`step_multispecies_1d!`, `step_multispecies_2d!`) take the same keywords, apart
from the 3D-only `electron_model`, `bcs` and `obstacle`. What the stepper does per step:

1. half-step Coulomb collisions (Strang), if an operator is supplied;
2. a field half step: composite moments, then `cld(N_sub_fields, 2)` Faraday–GLM substeps over `dt/2`;
3. a two-register SSP-RK2 Vlasov step in which **all species take each stage together**. Before each
   stage, Ohm's law is re-evaluated from the composite moments, with the **mass-weighted** `u_bulk` in
   the motional term and the **charge-weighted** `fields.u` in the Hall term;
4. a second field half step, then the second half-step of collisions.

This is the Strang coupling of the single-species steppers
([Mathematical Formulation](mathematical_formulation.md) §5.1), so the step is **second order** in
`dt` (orders 1.98–2.11 for each species and for `By` in 1D, 2D and 3D,
`test/test_temporal_convergence.jl`). With one species it reproduces `ssp_rk2_lowstorage_hybrid_step*!`
to $10^{-12}$.

Before Phase 14, the 2D and 3D steppers called the single-species hybrid stepper once per species.
That advanced `B` by an extra `dt` for every species, and computed E from one species' moments
instead of the composite ones. Results from those versions overstate the field evolution.

Strang splitting is also available directly:

```julia
using LingXiaoDG.Collisions, LingXiaoDG.MultiSpecies

strang_coulomb_step_1d!(state, fields, basis, grid, dt; op = coulomb_op, ws = coulomb_ws)
```

## 5. What is verified, and what is not

| Property | Gate | Test |
| :--- | :--- | :--- |
| Composite density and the two velocities | matches the analytic mixture formula | `test_multispecies_3d.jl` |
| 2D ↔ 3D moment parity | node-by-node agreement for a uniform state | `test_multispecies_3d.jl` |
| Single species collapses both velocities | equal to round-off | `test_multispecies_3d.jl` |
| Mass conservation over a coupled step | ≤ $10^{-10}$ relative | `test_multispecies_3d.jl`, `test_parity_multispecies.jl` |
| Coulomb Strang coupling in 3D | finite, mass conserved | `test_multispecies_3d.jl` |
| Charge neutrality of the composite | exact by construction | `test_parity_multispecies.jl` |

Not covered:

- **Momentum conservation.** The multi-species step conserves mass; there is no cross-species
  momentum or energy gate. Collisions are the only channel that moves momentum/energy between
  species, and that channel is gated in `test_coulomb_collisions.jl`.
- **More than three species.** Untested; the code has no hard limit but no coverage either.

## 6. Common mistakes

1. **One pool, two species.** Every species needs its own pool and manager; passing the same pool
   twice computes the mixture of a species with itself and silently halves the composite density.
2. **Forgetting `qm` on the second grid.** `create_dense_grid_*` defaults to `qm = 1.0`; an O⁺ pool
   built without `qm` will be accelerated like a proton.
3. **Recomputing the moments by hand.** Always call `compute_multispecies_moments_*!` before
   anything that reads `fields.n` or `fields.u`; the per-species arrays are not reduced
   automatically.
4. **Mixing the two velocities.** See §3 — this is the failure mode the
   $\mathrm{H^+}/\mathrm{O^+}$ regression test exists to catch.
