# Curvilinear Coordinates and IMEX Steppers

Two independent capabilities that both address the same problem — a stiffness that a fixed Cartesian
grid plus an explicit step handles badly:

- **curvilinear mappings** replace the Cartesian box with a body-fitted, non-uniform geometry while
  keeping the DG operators metric-free in the reference element;
- **IMEX ARK steppers** treat the velocity-space acceleration implicitly and the spatial advection
  explicitly, removing the gyrofrequency restriction on `dt`.

Both are degree-parameterised and neither is a default code path ([Support Matrix](support_matrix.md)
§1). The IMEX *hybrid* steps have a temporal-order gate (§2.2), and 2D curvilinear advection has
a spatial order-of-accuracy gate on a periodic wavy mesh (`test/test_curvilinear.jl`).

> [!IMPORTANT]
> **Experimental (`exp`):** `LingXiaoDG.Curvilinear` and `LingXiaoDG.IMEX` are standalone submodules not wired into `Simulation` / `step!`, and their symbols are not exported from top-level `LingXiaoDG`. Import them explicitly with `using LingXiaoDG.Curvilinear` and `using LingXiaoDG.IMEX`.

---

## 1. Curvilinear coordinates

### 1.1 Mappings

A mapping $\mathbf x(\xi, \eta)$ takes the reference square to the physical domain. Five are
provided:

| Mapping | Coordinates | Typical use |
| :--- | :--- | :--- |
| `AnnularSectorMapping2D(r_min, r_max, theta_min, theta_max)` | polar annulus sector $(r, \theta)$ | magnetosphere inner boundary, ring geometry |
| `ConformalSheathMapping2D(R_obs, R_outer, alpha, theta_min, theta_max)` | sheared sheath around a body | resolving a boundary layer on a structured mesh |
| `DipolarFluxTubeMapping2D(L_min, L_max, chi_min, chi_max, Rp)` | dipole field-aligned $(\chi, L)$ | flux-tube refinement around a planet |
| `WavyMapping3D(Lx, Ly, Lz, amp_x, amp_y, amp_z)` | sinusoidally distorted box | grid-turbulence-style perturbations |
| `SphericalShellMapping3D(...)` | spherical shell | radial refinement |

All are callable as `map(ξ, η)` and are subtypes of `AbstractCurvilinearMapping2D` /
`AbstractCurvilinearMapping3D`.

### 1.2 Metrics and the GCL identity

```julia
using LingXiaoDG, LingXiaoDG.Curvilinear

basis  = gll_basis(Val(4), Float64)
map    = AnnularSectorMapping2D(r_min = 1.0, r_max = 4.0, theta_min = 0.0, theta_max = 0.5π)
metric = compute_curvilinear_metric_2d(map, 4, 4, basis)   # 4x4 ELEMENTS, not nodes

metric.J            # Jacobian
metric.inv_J        # 1/J
metric.Ja_xi_1      # J a^ξ  (contravariant metric times Jacobian)
metric.Ja_eta_1     # J a^η
```

The **geometric conservation law** — the discrete statement that a uniform flow stays uniform — is

$$
D_\xi\left(J a^\xi\right) + D_\eta\left(J a^\eta\right) = 0,
$$

computed on the same GLL nodes as the solution. A metric assembly that is correct satisfies it to
machine precision, and one that carries a literal node count does not satisfy it at all (the residual
is O(1), not slightly larger):

```julia
res_x, res_y = verify_gcl_metric_invariants_2d(metric, basis)
max(res_x, res_y)      # <= 1e-12 at P = 3, 4, 5
```

A uniform free stream must also be preserved exactly, which is a stronger statement than the GCL
identity alone:

```julia
err = verify_freestream_curvilinear_2d(metric, basis, 1.0, 0.5)   # v = (1.0, 0.5)
```

### 1.3 Advection in a mapped geometry

```julia
rhs = zeros(Float64, P, P, Nx, Ny)
curvilinear_vlasov_x_advection_2d!(rhs, f_arr, vx, vy, metric, basis; periodic = (true, true))
```

The operator combines the conservative reference-space volume divergence of $J a^\xi v_\xi f$ with
inter-element upwind SAT surface fluxes and divides by $J$, so no chain rule is applied to $f$ itself.

> [!IMPORTANT]
> **2D only.** `compute_curvilinear_metric_3d` and `verify_gcl_metric_invariants_3d` exist for the 3D
> mappings, but there is **no 3D curvilinear advection operator** exported. A 3D mapped run is not
> supported today; the 3D pieces are metric verification only.

### 1.4 Degree support

Metric assembly, the GCL verifiers and the 2D advection operator all iterate
`1:length(basis.ξ)`. Verified at `P = 3, 4, 5` (`test/test_curvilinear_degree.jl`, gate: GCL residual
≤ $10^{-12}$), with `P = 4` bitwise unchanged against `test/reference_fingerprints.jl`. `P = 2` is not
covered.

> [!CAUTION]
> `compute_curvilinear_metric_2d(map, Nx, Ny, basis)` takes **element counts** in `Nx`, `Ny`, not node
> counts. Those stay literal at every degree; only the node axes follow `P`.

![Curvilinear spectral-element meshes and GCL / free-stream residuals across degrees P = 3, 4, 5](assets/figures/fig_curvilinear_gcl.png)

*Figure 1: curvilinear spectral-element geometry and discrete Geometric Conservation Law (GCL) verification. (a) `AnnularSectorMapping2D` ($r \in [1, 4], \theta \in [0, \pi/2]$) on $4\times 4$ elements with internal $P = 4$ GLL quadrature nodes colored by the metric Jacobian $J(x, y)$. (b) `ConformalSheathMapping2D` showing hyperbolic-sine boundary-layer GLL node clustering around a circular obstacle ($R = 1$). (c) Maximum discrete GCL identity and uniform free-stream advection residuals across $P \in \{3, 4, 5\}$, all holding to machine round-off ($\le 5\times 10^{-14}$) well below the $10^{-12}$ contract gate.*

---

## 2. IMEX ARK steppers

### 2.1 The split

The Vlasov equation is written as

$$
\partial_t f = \underbrace{-\mathbf v\cdot\nabla_{\mathbf x} f}_{\text{explicit } F} \;+\;
\underbrace{-\frac{q}{m}\left(\mathbf E + \mathbf v\times\mathbf B\right)\cdot\nabla_{\mathbf v} f}_{\text{implicit } G},
$$

where $G$ is linear in $f$ for a frozen field and therefore solvable with a small local system per
velocity line. The implicit treatment is what removes the gyrofrequency CFL restriction that
[Boris splitting](cfl_alleviation.md) removes by operator splitting instead.

### 2.2 Tableaus and steppers

```julia
using LingXiaoDG.IMEX

t2 = ars222()      # 2nd order, 2 implicit stages, L-stable
t3 = ars443()      # 3rd order, 4 stages (ARS(3,4,3)), L-stable
```

| Stepper | Order | Dimension |
| :--- | :---: | :--- |
| `imex_ark2_vlasov_step_1d!` | 2 | 1D3V, Vlasov only |
| `imex_ark3_vlasov_step_1d!` | 3 | 1D3V, Vlasov only |
| `imex_ark2_hybrid_step_1d!` | 2 | 1D3V, coupled fields |
| `imex_ark2_vlasov_step_2d!` | 2 | 2D3V, Vlasov only |
| `imex_ark2_hybrid_step_2d!` | 2 | 2D3V, coupled fields |

```julia
imex_ark2_hybrid_step_1d!(
    sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr;
    dt = dt_super, n_sub = 5, Te = 0.5, eta = 0.0
)
```

The hybrid steps are Strang-coupled to the subcycled field solver, like the explicit hybrid steppers
([Mathematical Formulation](mathematical_formulation.md) §5.1): field half step, ARS(2,2,2) Vlasov step
with B frozen, field half step. Passing a pre-allocated `ws = create_imex_workspace(pool, fields, basis)`
to `imex_ark2_vlasov_step_{1d,2d}!`, `imex_ark2_hybrid_step_{1d,2d}!`, or `imex_ark3_vlasov_step_1d!`
reuses the stage buffers, active-cell map, and Krylov GMRES scratch so steady-state host stepping runs at `0 B` per step. Inside the Vlasov step, E is re-evaluated from the moments of every
stage state. Each implicit stage is solved with E from its predictor, then E is recomputed from the
solution and the stage solved once more. That predictor–corrector pass makes the coupled step
**second order** (orders 2.02–2.10 for `f` and `By` in 1D and 2D, `test/test_temporal_convergence.jl`,
limiter off) at the cost of four implicit solves per step instead of two. `use_limiter` (default
`true`) controls the positivity limiter applied after the Vlasov step.

Before Phase 14 these steps evaluated E once from the step-start moments and advanced B over the
full step. They measured order ≈ 1, with errors about 300× larger at `dt = 0.02` on the same test.

The implicit velocity stage is `solve_implicit_velocity_stage_{1d,2d}!`; call it directly only if you
are building your own tableau. The stage decouples by spatial node. At each node the velocity blocks
are coupled by upwind fluxes across their faces. The block-local `P³ × P³` systems are LU-factorised
once per stage. The coupling between blocks is then solved by GMRES (Krylov.jl) on each node's velocity
space, preconditioned by one block Gauss–Seidel sweep (`solver = :gmres`, the default, to
`krylov_rtol = 1e-14`). Plain Gauss–Seidel (`solver = :gauss_seidel`) needs hundreds of sweeps once
`c_dt · Ω ≳ 1`, the regime IMEX is used for ([Performance](performance.md), M75). The `refresh_E!` keyword of `imex_ark2_vlasov_step_{1d,2d}!` is the hook
the hybrid steps use; leave it unset for a fixed-field Vlasov step.

### 2.3 Super-CFL stability

`verify_imex_super_cfl_stability_1d(factor = 10.0)` runs the same initial state three ways — free
streaming, one IMEX step at `factor × dt_CFL`, and one explicit SSP-RK3 step at the same `dt` — and
returns

```julia
(is_stable, max_f, explicit_unstable, spatial_mass_err, Omega_dt)
```

so the claim "IMEX is stable where explicit is not" is measured on every run rather than asserted.
The explicit step is expected to blow up (`explicit_unstable = true`) at `Ω_ci Δt = factor`.

### 2.4 Degree support and limits

`src/numerics/IMEX.jl` is parametrised on `length(basis.ξ)`; the tableau stage count is a separate,
degree-independent literal (4). Verified at `P = 3, 4, 5` (`test/test_imex_degree.jl`), `P = 4`
bitwise unchanged. Not covered: 3D IMEX, and spatial order-of-accuracy measurement.

---

## 3. Choosing a time integration and geometry

| Constraint | Use | Not this |
| :--- | :--- | :--- |
| Gyrofrequency limits `dt`; want operator splitting | Boris splitting (`boris_strang_step_*!`) — cheap, exact rotation | IMEX (heavier per step) |
| Strong field, want one consistent integrator | IMEX ARK with `ars443()` | Boris + SSP-RK3 (two limiting mechanisms to reason about) |
| High-velocity tails dominate the CFL | Velocity multi-rate LTS (`lts_*_step_*!`) | global `dt` reduction |
| Body-fitted geometry, 2D | `AnnularSectorMapping2D` / `ConformalSheathMapping2D` + curvilinear advection | a uniform Cartesian mesh (needs finer global resolution) |
| 3D body-fitted geometry | **Not supported** — no 3D advection operator | — |
| Default, no stiffness problem | `:lowstorage_rk2` | anything above |

See [CFL Alleviation & Steppers](cfl_alleviation.md) for the LTS and Boris derivations, and
[Numerical Verification](numerical_verification.md) for the convergence protocol that any new
integrator should be measured against.
