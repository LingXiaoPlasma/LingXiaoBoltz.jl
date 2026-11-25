# CFL Alleviation & Steppers

In magnetized kinetic plasma simulations, explicit time steps are severely constrained by the ion gyrofrequency acting on energetic velocity-space tails:

$$\Delta t \le \frac{C_{\text{CFL}}}{2p+1} \frac{\Delta v}{\Omega_{ci} v_{\max}}$$

When resolving diffuse shock foreshocks or magnetic reconnection outflows where $v_{\max} \sim 6\text{--}8\,v_A$, this condition forces an extremely small time step on the entire phase-space grid. `LingXiaoBoltz.jl` provides two experimental standalone algorithmic strategies in `LingXiaoBoltz.CFLAlleviation` (`exp` in the [Support Matrix](support_matrix.md)) to study lifting this bottleneck.

> [!IMPORTANT]
> **Experimental (`exp`):** `LingXiaoBoltz.CFLAlleviation` is a standalone submodule not wired into `Simulation` / `step!`, and its symbols are not exported from top-level `LingXiaoBoltz`. Import them explicitly with `using LingXiaoBoltz.CFLAlleviation`.

---

## 1. Velocity-Space Multi-Rate Local Time Stepping (LTS)

### Physical Rationale
Acceleration $a_\perp = \Omega_{ci} v_\perp$ grows with $|v|$, so the velocity-space CFL limit is set
by the outermost blocks. When most of `f` sits in slow blocks, advancing the whole phase space at the
step the tail needs wastes work.

### Shell Classification
`classify_velocity_shells` splits the active velocity blocks into two shells by the speed at the block
centre: **core** ($|v| \le r_\text{core}$) and **tail** ($|v| > r_\text{core}$).

```julia
using LingXiaoBoltz
using LingXiaoBoltz.CFLAlleviation

shells = classify_velocity_shells(grid, pool, mgr; r_core = 1.5)
println("core blocks: ", shells.n_core, ", tail blocks: ", shells.n_tail)
```

### Multi-Rate Integration
`lts_vlasov_step_{1d,2d}!` advances both shells by the same `dt` at a 2:1 rate:

- **core**: one Heun (SSP-RK2) step of `dt`. Its predictor $f_c = f^n + \Delta t\, L(f^n)$ is taken
  first; its corrector sees the tail's *final* values;
- **tail**: two Heun steps of `dt/2`, seeing core values interpolated linearly in time between $f^n$
  and $f_c$ (accurate to $O(\Delta t^2)$).

`pool.f` and `pool.rhs` alternate as stage registers so that every stage reads both shells at that
stage's time; no extra register is needed.

```julia
lts_vlasov_step_1d!(pool, fields, basis, grid, shells; dt = dt)
lts_hybrid_step_1d!(pool, fields, basis, grid, mgr, shells; dt = dt, n_sub = 4)
```

**Accuracy and conservation.** The step is **second order**, including the shell interface.
`test/test_stepper_integrity.jl` checks that an all-tail step equals two Heun steps of `dt/2`, and an
all-core step one Heun step of `dt`, to $10^{-13}$. On a mixed-shell problem it gates the order at
$\ge 1.8$ (measured 2.56, 2.27 on rough random data). The two sides of the interface evaluate their
fluxes from different stage states, so the fluxes don't match exactly. Mass is conserved only to that
coupling error, **not** to round-off: $3.2\times10^{-5}$ relative to the single-rate step after four
steps.

`lts_hybrid_step_{1d,2d}!` is Strang-coupled to the field solver like the other hybrid steppers.
E is re-evaluated from the moments of the register holding each stage's state, so the coupled step is
**second order** (orders 2.01–2.10 for `f` and `By` in 1D and 2D; see
[Numerical Verification](numerical_verification.md) §9).

No speedup has been measured for this scheme. A tail step costs 4 stage evaluations per block and a
core step 2, against 2 for the single-rate step at the tail's stable `dt/2`. The gain is the
fraction of blocks in the core, minus the extra copies.

---

## 2. Exact Boris Rotational Operator Splitting

### Operator Splitting Formulation
Under pure magnetic Lorentz force, ion velocity trajectories are exact rigid-body circular rotations in velocity space. We decompose the Vlasov operator into:

$$\frac{\partial f}{\partial t} = \mathcal{L}_{\text{adv}}(f) + \mathcal{L}_{\text{rot}}(f)$$

where:
- $\mathcal{L}_{\text{adv}}(f) = -\mathbf{v} \cdot \nabla_{\mathbf{x}} f - \frac{q_i}{m_i} \mathbf{E} \cdot \nabla_{\mathbf{v}} f$ (Spatial advection + Electrostatic acceleration).
- $\mathcal{L}_{\text{rot}}(f) = -\frac{q_i}{m_i} (\mathbf{v} \times \mathbf{B}) \cdot \nabla_{\mathbf{v}} f$ (Pure cyclotron rotation).

We integrate the system using second-order Strang splitting:
$$\mathcal{S}_{\Delta t} = \mathcal{A}_{\Delta t / 2} \circ \mathcal{R}_{\Delta t} \circ \mathcal{A}_{\Delta t / 2}$$

### Analytical Rodrigues Velocity Map
The rotation operator $\mathcal{R}_{\Delta t}$ maps the velocity coordinate of each GLL node analytically:

$$\mathbf{v}(t + \Delta t) = \mathbf{v} \cos\theta + (\hat{\mathbf{b}} \times \mathbf{v}) \sin\theta + \hat{\mathbf{b}} (\hat{\mathbf{b}} \cdot \mathbf{v})(1 - \cos\theta)$$

where:
$$\theta = \Omega_{ci}(\mathbf{x}) \Delta t, \qquad \hat{\mathbf{b}} = \frac{\mathbf{B}(\mathbf{x})}{\|\mathbf{B}(\mathbf{x})\|}$$

The rotated distribution is projected back onto the GLL velocity nodes by Lagrange interpolation of the current basis degree (exact for quadratics at the default $P = 4$; the lookup follows `basis.ξ`, so it is correct at every supported degree):

```julia
using LingXiaoBoltz.CFLAlleviation

# Execute second-order Boris Strang split step
boris_strang_step_1d!(pool, fields, basis, grid, mgr; dt = dt, work = sim.work)
```

### Super-CFL Stability
Because the circular cyclotron rotation is solved analytically rather than through explicit polynomial differentiation, **$\Omega_{ci}$ is completely decoupled from the numerical CFL limit**. The simulation remains unconditionally stable at time steps **$5\times\text{--}10\times$ larger** than the standard explicit CFL limit.

---

## 3. Which alleviation should I use?

Three mechanisms remove three different restrictions, and they compose badly if applied blindly.

| Restriction | Mechanism | Steppers | Cost per step |
| :--- | :--- | :--- | :--- |
| Gyrofrequency $\Omega_{ci} \Delta t \le 2$ | **Boris rotational splitting** — exact Rodrigues rotation, projected back to the GLL nodes | `boris_strang_step_{1d,2d}!`, `boris_rotation_step_{1d,2d,3d}!` | one rotation + one interpolation |
| Gyrofrequency, but you want a single consistent integrator | **IMEX ARK** — implicit velocity stage, explicit spatial advection | `imex_ark2_hybrid_step_{1d,2d}!`, `imex_ark3_vlasov_step_1d!` | one implicit solve per stage |
| High-velocity tails dominating the advective CFL | **Velocity multi-rate LTS** — tail at `dt/2`, core at `dt` | `lts_vlasov_step_{1d,2d}!`, `lts_hybrid_step_{1d,2d}!` | shell-dependent |
| Nothing pathological | plain SSP-RK (`:ssprk3`, `:lowstorage_rk2`) | `ssp_rk3_hybrid_step_*!`, `ssp_rk2_lowstorage_hybrid_step_*!` | cheapest |

Rules of thumb:

- Use **one** alleviation mechanism per run. Boris splitting and IMEX both target $\Omega_{ci}$; LTS
  targets the velocity-space CFL. Combining two that target the same restriction buys nothing and
  makes the stability argument unverifiable.
- Boris splitting is the cheapest and is the default choice for magnetised 1D3V/2D3V runs.
- IMEX is preferable when the field is strong and you want one time integrator for the whole system,
  or when the explicit velocity CFL is also restrictive. It has no 3D stepper.
- LTS pays off only when `f` is concentrated in slow shells; it is wasted effort on a broad thermal
  distribution.

All of these are degree-parameterised (`P = 2…5` for the CFL-alleviation kernels, `P = 3,4,5` for
IMEX) with `P = 4` bitwise unchanged — see the [Support Matrix](support_matrix.md) §1.

> [!TIP]
> The geometry side of this story — body-fitted curvilinear mappings, their GCL invariants, and how
> they interact with the explicit CFL — is in [Curvilinear Coordinates and IMEX](curvilinear_imex.md).
