# Electron Closures and Collisions

Two optional physics layers sit on top of the hybrid Vlasov–Darwin core: the **electron closure**
(how $\mathbf{P}_e$ enters Ohm's law) and the **collision operators** (how $f$ is relaxed in velocity
space). Both are off by default and both are conservative when enabled.

The derivations are in [Mathematical Formulation](mathematical_formulation.md) §3.1–§3.2 (closures),
§7 (Coulomb operator), and §8 (collisional E-region model). This page is the user guide: what to select, what it costs, and how to
tell that it worked.

## 1. Electron models

`Simulation(...; Te, electron_model, electron_mass)` selects the closure. The field is stored in
`sim.metadata["electron_model"]`.

| `electron_model` | Ohm's law term | Extra state | Cost |
| :--- | :--- | :--- | :--- |
| `:isothermal` (default) | $-\nabla(n T_e)/(q n)$ with scalar $T_e$ | none (`Te` scalar) | none |
| `:adiabatic` | $-\nabla(T_e n^{\gamma_e})/(q n)$ with scalar `Pe` | scalar `Pe` | one gradient per substep |
| `:pe` | $-\nabla P_e/(q n)$, differentiating the stored `Pe` array | scalar `Pe` | one gradient per substep |
| `:cgl` | $-\nabla\cdot\mathbf{P}_e/(q n)$ with the double-adiabatic tensor | `Pe_par`, `Pe_perp` | tensor divergence + two advections |
| `:inertial` | `:isothermal` plus $+\frac{m_e}{n}\partial_t\mathbf J$ (1D Helmholtz / stage difference) | `J_prev` in the workspace | one backward difference per Faraday substep |

`electron_model = :inertial` requires `electron_mass > 0`; otherwise the constructor throws
`ArgumentError`. A negative mass throws for any model.

```julia
sim = Simulation(
    CPU();
    dim = 2, Nx = 32, Ny = 16, Nv = (4, 4, 4),
    x_bounds = (-8.0, 8.0), y_bounds = (-4.0, 4.0),
    Te = 0.5,                 # initialises Pe = Pe_par = Pe_perp = n Te
    electron_model = :cgl
)

sim.fields.Pe_par       # nothing for :isothermal, an array for :cgl / :inertial
sim.fields.Pe_perp      # likewise
```

Under `:isothermal` the anisotropic arrays are `nothing` and the energy partition carries no
anisotropic terms — that is checked bitwise by `test/test_electron_closure.jl`, so enabling CGL
cannot silently change a run that did not ask for it.

The CGL pressures are advanced by the double-adiabatic invariants

$$
\frac{D}{Dt}\!\left(\frac{P_{e\parallel}B^2}{n^3}\right) = 0,
\qquad
\frac{D}{Dt}\!\left(\frac{P_{e\perp}}{nB}\right) = 0,
\qquad
\mathbf u_e = \mathbf u_i - \frac{\mathbf J}{n},
$$

sub-stepped and positivity-clamped:

```julia
advance_electron_pressure_cgl!(sim.fields, sim.basis, sim.grid, dt; n_sub = 2, periodic = true)
```

`initialize_electron_pressure!(fields, Te)` sets `Pe`, `Pe_par` and `Pe_perp` from the current
density, which is what `Simulation` does for you when `Te` is given.

### How to tell it worked

![CGL mirror force profile and spectral convergence versus spatial resolution](assets/figures/fig_cgl_mirror_force.png)

*Figure 1: `examples/demo_electron_cgl.jl` verification of the double-adiabatic CGL pressure tensor divergence. (a) Spatial modulation of the magnetic bottle $|\mathbf{B}(x)|/B_0$ and the resulting parallel mirror force $\mathbf{b}\cdot(\nabla\cdot\mathbf{P}_e)$, comparing the exact analytic profile against discrete DG-GLL nodal values at $N = 8$ and $N = 16$. (b) Spectral convergence of the relative $L^2$ error across $N \in \{8, 16, 32, 64\}$ at third order $\mathcal{O}(N^{-3})$ ($p = 3$), passing the 2 % CI gate from $N = 16$ onward.*

- **Mirror force.** In a static field with $\lvert\mathbf B\rvert$ varying along $\mathbf b$, the
  discrete parallel force must satisfy
  $\mathbf b\cdot(\nabla\cdot\mathbf P_e) = \partial_s P_{e\parallel} - (P_{e\parallel}-P_{e\perp})\,\mathbf b\cdot\nabla\ln B$.
  Measured: 0.67 % relative error at $N = 16$, 0.084 % at $N = 32$ (gate: ≤ 2 %).
  `examples/demo_electron_cgl.jl` reproduces this table.
- **Energy partition.** `compute_energy_partition(sim)` gains `E_pe_par` and `E_pe_perp`; the total
  closes to $10^{-12}$ relative over 500 steps.
- **Positivity.** $\min P_{e\parallel}, P_{e\perp} \ge 0$ at every step.

> [!NOTE]
> Whistler dispersion with electron inertia has **not** been validated against an analytic root yet;
> the inertia term is verified only in its zero and backward-difference limits
> (`test/test_electron_closure.jl`). Treat `:inertial` as available-but-unbenchmarked.

### Electron–neutral collisions and quasineutral E-region mobility

Passing `nu_en > 0` ($\nu_{en}$ in $\Omega_{ci}$ units) with `electron_mass > 0` ($m_e / m_i$) adds
collisional electron–neutral drag $-\alpha_e (\mathbf u_e - \mathbf u_n)$ with
$\alpha_e = (m_e / m_i)\,\nu_{en}$ to Generalized Ohm's law:

```math
\mathbf E = -\mathbf u_e \times \mathbf B - \frac{1}{n}\nabla\cdot\mathbf P_e
- \alpha_e(\mathbf u_e - \mathbf u_n),
\qquad \mathbf u_e = \mathbf u_i - \frac{\mathbf J}{n}.
```

In the quasineutral electrostatic E-region regime (`stepper = :quasineutral`, which enforces periodic
spatial boundaries across all active dimensions via `ArgumentError`), inverting
$\alpha_e \mathbf I + (\cdot)\times\mathbf B$ via `electron_mobility_tensor(Bx, By, Bz, alpha_e)`
yields the 3D Pedersen, Hall, and parallel mobility relation
$\mathbf u_e = \mathbf u_n - \boldsymbol\mu_e(\mathbf B, \alpha_e)\mathbf F$, where
$\mathbf F = \mathbf E_0 - \nabla\phi + \mathbf u_n \times \mathbf B + \nabla P_e / n$, and
solves $\nabla\cdot\mathbf J = \nabla\cdot[n(\mathbf u_i - \mathbf u_e)] = 0$ for $\phi$
(with `apply_limiter = false` recommended for linear dispersion/convergence studies; `qn_itmax` may
be overridden through `step!`). In electromagnetic hybrid mode (`:ssprk3` / `:lowstorage_rk2`), 2D/3D
`compute_ohm_electric_field_2d!` / `_3d!` applies the smooth vacuum regularization
`w_hall = n / (n^2 + n_floor)` consistently across the Hall, pressure-gradient, and electron–neutral
drag terms so $\mathbf u_{e,\mathrm{reg}} = \mathbf u_i - w_{\mathrm{hall}}\mathbf J$ remains bounded
as $n \to 0$. When `nu_en == 0`, the Generalized Ohm's law fast path is unchanged.

## 2. Collision operators

Three collision operators serve distinct physical regimes. The experimental `LingXiaoBoltz.Collisions`
module provides Dougherty and Coulomb operators in velocity-space weak DG form with BR2/SIPG jump
penalties; by contrast, `LingXiaoBoltz.NeutralBGK` (`BGKCollisionOperator`) relaxes ions toward a fixed
neutral Maxwellian and is wired directly into `Simulation` and `step!`.

### Fixed-neutral BGK collisions (`step!`-integrated, unconditionally stable)

`BGKCollisionOperator(; nu, Tn, un)` defines the ion–neutral BGK operator

```math
\left(\frac{\partial f_i}{\partial t}\right)_{\mathrm{BGK}}
= -\nu_{in}\bigl(f_i - n_i M_n(\mathbf v; T_n, \mathbf u_n)\bigr),
```

where $M_n$ is normalized per spatial element by discrete GLL quadrature so local ion mass is
conserved to round-off while ion momentum and temperature relax toward $(\mathbf u_n, T_n)$.
Coupled with `Simulation` (`stepper = :ssprk3`, `:quasineutral`, or 1D-only `:vlasov_rk3`), `step!` advances
Vlasov–BGK using a second-order exponential time differencing Runge–Kutta scheme (`ETD2RK`) on the
idempotent BGK projection $\mathcal C_{\mathrm{BGK}} = -\nu_{in}(I - P)$ ($P^2 = P$). Evaluating
$\exp(-\nu_{in}\Delta t)$, $\varphi_1(-\nu_{in}\Delta t)$, and $\varphi_2(-\nu_{in}\Delta t)$
analytically in $[0, 1]$ per node avoids stiffness amplification at arbitrarily large
$\nu_{in}\Delta t$ and eliminates any $\Delta t\,\nu_{in} \lesssim 10^{-3}$ sub-CFL constraint.
When `nu = 0.0`, `:vlasov_rk3` and `:quasineutral` fall back to third-order `SSP-RK3`, while `:ssprk3`
uses `SSP-RK3` Vlasov stages inside its second-order Strang field–particle composition; at stiff
$\nu_{in}\Delta t \gtrsim 10$ on advection-dominated tail blocks, pass `apply_limiter = false` to
avoid negative tail block-mean clipping under the positivity limiter.

```julia
using KernelAbstractions: CPU
using LingXiaoBoltz

bgk = BGKCollisionOperator(nu = 20.0, Tn = 1.0, un = (0.0, 0.0, 0.0))
sim = Simulation(
    CPU();
    dim = 1, Nx = 16, Nv = (8, 8, 8),
    x_bounds = (0.0, 2π), v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)),
    Bx = 0.0, Te = 1.0, electron_mass = 5.446e-4, nu_en = 400.0,
    E0 = (0.0, 2.0, 0.0), collisions = bgk, stepper = :quasineutral,
)
sim.fields.Bz .= 1.0
# Seed initial ion VDF into sim.pool.f (e.g. shifted Maxwellian in velocity space), then advance:
sim.pool.f .= 1.0e-3
dt = compute_vlasov_dt(sim)
step!(sim; dt = dt, apply_limiter = false)
```

> [!IMPORTANT]
> **Experimental (`exp`):** `LingXiaoBoltz.Collisions` (and `LingXiaoBoltz.MultiSpecies` for multi-species
> Strang wrappers) is a standalone submodule not wired into `Simulation` / `step!`, and its
> symbols are not exported from top-level `LingXiaoBoltz`. Import them explicitly with
> `using LingXiaoBoltz.Collisions` (and `using LingXiaoBoltz.MultiSpecies`).

| | `BGKCollisionOperator` (`NeutralBGK`) | `DoughertyCollisionOperator` | `CoulombCollisionOperator` |
| :--- | :--- | :--- | :--- |
| Physics | Relaxation toward a **fixed neutral** Maxwellian $M_n(\mathbf v; T_n, \mathbf u_n)$ | Relaxation-time (Lenard–Bernstein) operator toward **the species' own** moments | Test-particle friction–diffusion against **every other species** |
| Rate | $\nu_{in}$ = constant (ETD2RK / exact exponential, stiffly stable) | $\nu_{\text{coll}}$ = constant | $\nu_{\alpha\beta}(v) \propto n_\beta Z_\alpha^2 Z_\beta^2 \ln\Lambda / \bigl(m_\alpha^2(\lvert\mathbf v - \mathbf u_\beta\rvert^2 + v_{\text{cut}}^2 + v_{th,\beta}^2)^{3/2}\bigr)$ |
| Species | single (`Simulation(..., collisions = op)`) | single (standalone) | multi-species state (`MultiSpeciesState{1,2,3}D`) |
| Conserves | local ion **mass** ($n_i$) | mass, momentum, energy | mass **per species**, total momentum, total energy |
| Typical use | E-region ion–neutral collisions, Farley–Buneman instability | thermalising a single ion population, numerical smoothing | ion temperature equilibration, $H$-theorem checks |

```julia
using LingXiaoBoltz.Collisions

# Dougherty: single pool, constant rate
op = DoughertyCollisionOperator(nu = 0.01, sigma = 8.0)
dougherty_collision_step!(sim.pool, sim.basis, sim.grid, sim.mgr, dt; op = op, n_sub = 2)

# Coulomb: multi-species state, one workspace reused every step
op  = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 1.0, sigma = 2.0)
ws  = create_coulomb_workspace(state)
coulomb_collision_step!(state, basis, grid, dt; op = op, ws = ws)
```

### Stiffness: read this before choosing `dt`

The explicit collision step is **stiff**. The SIPG penalty and the velocity block coupling limit

$$
\Delta t\,\nu \lesssim 10^{-3}
$$

in the configuration the test suite uses ($\sigma = 2$, $\ln\Lambda = 10$, `nu_scale = 1`). Exceeding
it does not fail loudly: the run stays finite for a while, then the temperature gap starts to
*increase* and the density drifts. That is the diagnostics working, not physics.

Three remedies, in order of preference:

1. lower `dt` for the collision sub-step only (Strang splitting lets you use a different step than
   the Vlasov/Faraday part);
2. raise `n_sub` (the operator is sub-cycled internally, `Δt_sub = Δt / n_sub`);
3. raise `sigma` — a narrower velocity-block coupling but a stricter penalty, so this usually makes
   things worse: keep `sigma = 2` for production and reserve `8` for smoke tests.

`examples/demo_coulomb_relaxation.jl` runs 200 steps of H⁺/O⁺⁺ equilibration at `dt = 1e-4`, prints
the temperature gap closing, and asserts monotone entropy and mass conservation.

### Coupling to the Vlasov step

Strang splitting gives second-order accuracy in `dt` and keeps both halves independent:

```julia
using LingXiaoBoltz.Collisions, LingXiaoBoltz.MultiSpecies

# single-species
strang_collision_step_1d!(pool, fields, basis, grid, mgr, dt; op = dougherty_op, work = sim.work)

# multi-species, 1D/2D/3D
strang_coulomb_step_1d!(state, fields, basis, grid, dt; op = coulomb_op, ws = ws)

# or hand the operator straight to the stepper
step_multispecies_3d!(state, fields, basis, grid, dt; coulomb = coulomb_op, coulomb_ws = ws)
```

### How to tell it worked

![Cross-species temperature equilibration, monotone entropy production, and velocity thermalization under the Coulomb operator](assets/figures/fig_coulomb_relaxation.png)

*Figure 2: `examples/demo_coulomb_relaxation.jl` over 200 steps. (a) Cold $\mathrm{H}^+$ heats while hot $\mathrm{He}^{2+}$ cools along the exponential equilibration trajectory toward the energy-conserving equilibrium temperature $T_{\text{eq}}$, closing the relative gap from 173.9 % to 154.2 % while conserving mean thermal energy. (b) Kinetic entropy production $\Delta S(t)$ is strictly non-decreasing (discrete $H$-theorem) with equal-and-opposite inter-species energy transfer $\Delta E_{\mathrm{H}^+} + \Delta E_{\mathrm{He}^{2+}} = 0$. (c) 1D marginal velocity distributions $f_s(v_x)$ and their thermalization shift $\Delta f_s(v_x)$.*

| Property | Test | Measured |
| :--- | :--- | :--- |
| Mass (per species), momentum, energy | `test_coulomb_collisions.jl` | drift ≤ $10^{-13}$ relative |
| $H$-theorem | `test_coulomb_collisions.jl` | entropy non-decreasing over 200 steps |
| Equipartition rate | `test_coulomb_collisions.jl` | 4.4 % against the analytic quadrature (gate 5 %) |
| Dougherty invariants & SIPG jump penalties (1D/2D/3D) | `test_collisions.jl` | mass, momentum, energy ≤ $10^{-12}$ on anisotropic states |
| Strang coupling | `test_multispecies_3d.jl` | mass conserved to $10^{-10}$ over a stiff step |

`measure_species_moments(state, basis, grid)` returns `n`, `ux`, `uy`, `uz` and `vth2` per species;
`verify_h_theorem(f_init, f_final, basis, grid, mgr)` returns the entropy change and whether it is
monotone.

## 3. Which one should I use?

| Situation | Electron model | Collisions |
| :--- | :--- | :--- |
| Standard hybrid run, electron scales unresolved | `:isothermal` | none — that is the point of a hybrid model |
| Electron pressure gradients matter, $T_e$ spatially varying | `:pe` with a `Te` profile | none |
| Strong field-line compression, mirror geometry, anisotropic electrons | `:cgl` | none |
| Whistler-scale dynamics, $k d_e \sim 0.1$–$0.5$ | `:inertial` (check the stability limit first) | none |
| E-region Farley–Buneman / collisional ionosphere (`nu_en > 0`, `stepper = :quasineutral`) | `:isothermal` (or `:adiabatic` / `:pe`) | `BGKCollisionOperator` (ETD2RK via `step!`, unconditionally stable in $\nu_{in}\Delta t$) |
| Single ion population needs numerical thermalisation | `:isothermal` | `DoughertyCollisionOperator`, `nu ≲ 0.1/dt` |
| Two or more ion species with different temperatures | `:isothermal` | `CoulombCollisionOperator` + `MultiSpeciesState` |
| Long-run entropy or conservation audit | any | either, with `ws` supplied so the step allocates nothing |

Two rules of thumb that save time:

- Do not enable `:cgl` to "improve accuracy" on a problem without a pressure anisotropy — it adds
  two advections per step and changes nothing that is resolved.
- Do not enable Coulomb collisions to stabilise a run that is blowing up for another reason; the
  operator is stiff and adds its own `dt` restriction.
