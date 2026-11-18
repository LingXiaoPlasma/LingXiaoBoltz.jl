# Mathematical Formulation

`LingXiaoDG.jl` solves the kinetic-ion / fluid-electron hybrid plasma equations using high-order Discontinuous Galerkin (DG) methods formulated with nodal Gauss-Lobatto-Legendre (GLL) tensor-product bases.

---

## 1. Nodal GLL Basis & SBP Properties

Each physical element in physical and velocity space is mapped to the canonical reference cube $[-1, 1]^d$. On $[-1, 1]$, we employ polynomial interpolation with $P$ Gauss-Lobatto-Legendre (GLL) nodes, i.e. degree $p = P - 1$. The basis is degree-parameterised; $P$ is a compile-time parameter and the supported range is $P \in \{2,3,4,5\}$ ([Support Matrix](support_matrix.md) §1).

The **default** is $P = 4$ ($p = 3$), whose nodes and weights are

$$\xi \in \left\{ -1, -\frac{1}{\sqrt{5}}, \frac{1}{\sqrt{5}}, 1 \right\}, \qquad
w \in \left\{ \frac{1}{6}, \frac{5}{6}, \frac{5}{6}, \frac{1}{6} \right\}, \qquad \sum_{j=1}^{4} w_j = 2 .$$

Everything below is written for general $P$; the $P = 4$ stencil is only the default instantiation. See [Degree and Basis](degree_and_basis.md) for how to select it.

### Summation-By-Parts (SBP) Operators
Because the quadrature nodes coincide with the interpolation nodes (collocated discretization), the mass matrix is strictly diagonal:
$$M_{ij} = w_i \delta_{ij}$$

The differentiation matrix $D_{ij} = \ell_j'(\xi_i)$ satisfies the discrete integration-by-parts / SBP identity
$$M D + D^{\mathsf T} M = B = \operatorname{diag}(-1, 0, \dots, 0, 1)$$
with $P-2$ interior zeros at general $P$ (the identity is verified to $10\,\epsilon_{\text{mach}}$ for
$P = 2,\dots,6$ in `test/test_basis_degree.jl`).

This guarantees strict discrete energy conservation and numerical stability when coupled with Simultaneous Approximation Term (SAT) upwind numerical interface fluxes.

### Free-Stream Preservation
Under collocated nodal GLL discretization with metric identities $\nabla_{\mathbf{v}} \cdot (\mathbf{v} \times \mathbf{B}) \equiv 0$, uniform distribution functions $f(\mathbf{x}, \mathbf{v}) \equiv \text{const}$ in spatially varying electromagnetic fields preserve $f \equiv \text{const}$ to machine precision ($< 10^{-14}$).

---

## 2. Kinetic Vlasov Equation

The evolution of the ion velocity distribution function $f(\mathbf{x}, \mathbf{v}, t)$ is governed by the collisionless Vlasov equation written in conservative divergence form:

$$\frac{\partial f}{\partial t} + \nabla_{\mathbf{x}} \cdot (\mathbf{v} f) + \nabla_{\mathbf{v}} \cdot (\mathbf{a} f) = 0$$

where the Lorentz acceleration is:
$$\mathbf{a}(\mathbf{x}, \mathbf{v}, t) = \frac{q_i}{m_i} \left( \mathbf{E}(\mathbf{x}, t) + \mathbf{v} \times \mathbf{B}(\mathbf{x}, t) \right)$$

On each element boundary face, numerical fluxes are evaluated using the standard upwind numerical flux:
$$F^* = \frac{1}{2} \left[ F_L + F_R - |\lambda_{\max}| (f_R - f_L) \right]$$

---

## 3. Generalized Ohm's Law

Electrons are modeled as a massless neutralizing fluid ($m_e \to 0$). Force balance on the electron fluid yields the Generalized Ohm's Law:

$$\mathbf{E} = -\mathbf{u}_i \times \mathbf{B} + \underbrace{\frac{(\nabla \times \mathbf{B}) \times \mathbf{B}}{\mu_0 e n_i}}_{\text{Hall Term}} - \underbrace{\frac{\nabla P_e}{e n_i}}_{\text{Electron Pressure}} + \underbrace{\eta \mathbf{J}}_{\text{Resistivity}}$$

where:
- $\mathbf{u}_i = \frac{1}{n_i} \int \mathbf{v} f \, d^3\mathbf{v}$ is the ion bulk velocity.
- $n_i = \int f \, d^3\mathbf{v}$ is the ion number density.
- $P_e = n_e k_B T_e$ is the electron scalar pressure (assuming isothermal or adiabatic electrons, $P_e \propto n_e^\gamma$).
- $\mathbf{J} = \frac{1}{\mu_0} \nabla \times \mathbf{B}$ is the total electric current.

### 3.0 Two ion velocities in a multi-species plasma

With more than one ion species the single symbol $\mathbf{u}_i$ hides two different
velocities, and using one where the other belongs is a real physics error:

| Symbol | Definition | Where it enters |
| :--- | :--- | :--- |
| `fields.ux/uy/uz` | $\dfrac{\sum_s Z_s n_s \mathbf{u}_s}{\sum_s Z_s n_s}$ — **charge-weighted**, i.e. $\mathbf{J}_i/(e n_e)$ | Hall term $(\nabla\times\mathbf{B})\times\mathbf{B}/(\mu_0 e n_e)$ |
| `u_bulk` (workspace) | $\dfrac{\sum_s m_s n_s \mathbf{u}_s}{\sum_s m_s n_s}$ — **mass-weighted** | motional term $-\mathbf{u}\times\mathbf{B}$ |

For a single species both reduce to the same vector, which is why the single-species results
are unchanged. `compute_multispecies_moments_{1d,2d,3d}!` fills both, and
`step_multispecies_{1d,2d,3d}!` passes `u_bulk` into the Faraday sub-cycling and Ohm's law
through the `u_bulk` keyword.

### 3.1 Electron pressure closures (`electron_model`)

The closure is selected when the grid is allocated (`Simulation(...; electron_model = ...)`)
and is carried through every stepper as a keyword argument.

| `electron_model` | Pressure term in Ohm's law | Storage |
| :--- | :--- | :--- |
| `:isothermal` (default) | $-\dfrac{T_e}{n}\nabla n$ | scalar `Te`, no extra arrays |
| `:adiabatic` | $-\dfrac{1}{n}\nabla(T_e n^{\gamma_e})$ | `fields.Pe` array |
| `:pe` | $-\dfrac{1}{n}\nabla P_e$ | `fields.Pe` array |
| `:cgl` | $-\dfrac{1}{n}\nabla\cdot\mathbf{P}_e$ | `fields.Pe_par`, `fields.Pe_perp` |
| `:inertial` | $-\dfrac{T_e}{n}\nabla n + \dfrac{m_e}{n}\partial_t\mathbf{J}$ | scalar `Te`, `StepWorkspace.J_prev` |

For `:cgl` the electron pressure is the double-adiabatic tensor

$$\mathbf{P}_e = P_{e\perp}\,\mathbf{I} + (P_{e\parallel} - P_{e\perp})\,\mathbf{b}\otimes\mathbf{b},
\qquad \mathbf{b} = \mathbf{B}/\lvert\mathbf{B}\rvert,$$

advanced by advecting its adiabatic invariants with the electron flow
$\mathbf{u}_e = \mathbf{u}_i - \mathbf{J}/n$:

$$\frac{D}{Dt}\!\left(\frac{P_{e\parallel} B^2}{n^3}\right) = 0, \qquad
\frac{D}{Dt}\!\left(\frac{P_{e\perp}}{n B}\right) = 0, \qquad
\frac{D}{Dt} = \partial_t + \mathbf{u}_e\cdot\nabla .$$

The divergence is expanded with the existing SBP derivatives,

$$\nabla\cdot\mathbf{P}_e = \nabla P_{e\perp} + \mathbf{b}\,\partial_s(P_{e\parallel}-P_{e\perp})
+ (P_{e\parallel}-P_{e\perp})\bigl[(\nabla\cdot\mathbf{b})\,\mathbf{b} + (\mathbf{b}\cdot\nabla)\mathbf{b}\bigr],$$

so that its parallel projection reproduces the mirror-force identity

$$\mathbf{b}\cdot(\nabla\cdot\mathbf{P}_e) = \partial_s P_{e\parallel}
- (P_{e\parallel}-P_{e\perp})\,\mathbf{b}\cdot\nabla\ln B .$$

Both invariants are advected with `n_sub` sub-steps per macro step and the pressures are
clamped at zero, which keeps `min P_par, P_perp >= 0` under refinement.  The energy
partition (`compute_energy_partition`) then reports

$$E_{pe,\parallel} = \tfrac12\int P_{e\parallel}\,dV, \qquad
E_{pe,\perp} = \int P_{e\perp}\,dV, \qquad E_\text{fluid} = E_{pe,\parallel} + E_{pe,\perp},$$

replacing the scalar $T_e/(\gamma_e-1)\int n\,dV$ term.  With `:isothermal` both new terms
are exactly zero and the previous energy accounting is unchanged.

### 3.2 Electron inertia (`:inertial`)

Setting `electron_model = :inertial` adds the electron-inertia correction to the generalized
Ohm law,

$$\mathbf{E} = -\mathbf{u}_i\times\mathbf{B} + \frac{\mathbf{J}\times\mathbf{B}}{n}
- \frac{T_e}{n}\nabla n + \eta\mathbf{J} + \frac{m_e}{n}\,\partial_t \mathbf{J},$$

with the mass supplied as `Simulation(...; electron_mass = m_e)`.  The inertia term is the
leading (linear) part of $-\frac{m_e}{q}\frac{D\mathbf{u}_e}{Dt}$; the advective piece
$\mathbf{u}_e\cdot\nabla\mathbf{u}_e$ is quadratic in the perturbation and is not retained by
the sub-cycled formulation.

$\partial_t\mathbf{J}$ is discretised as a backward difference over the Faraday sub-steps,
using the same SBP curl as the Ohm solver:

$$\partial_t\mathbf{J}\big|^{(k)} \approx
\frac{\mathbf{J}(\mathbf{B}^{k}) - \mathbf{J}(\mathbf{B}^{k-1})}{\Delta t_B},
\qquad \Delta t_B = \frac{\Delta t}{N_{\text{sub}}}.$$

The snapshot $\mathbf{J}^{k-1}$ lives in `StepWorkspace.J_prev` (three field-sized buffers,
allocated once per simulation) and is refreshed with the discrete curl
(`fill_current_density_1d!/2d!/3d!`) at the start of every sub-cycle, so the whole correction
adds no per-step allocation and no new array to the field state.  A positive `electron_mass`
is mandatory: `Simulation` and the three Ohm solvers raise `ArgumentError` otherwise, which
keeps `m_e = 0` from silently reproducing the isothermal model.

With the default `:isothermal` closure the branch is never entered and the electric field is
bit-for-bit identical to the pre-inertia implementation.

---

## 4. Hyperbolic Dedner GLM Divergence Cleaning

In multi-dimensional simulations ($d \ge 2$), numerical truncation errors can generate non-zero magnetic divergence ($\nabla \cdot \mathbf{B} \neq 0$). `LingXiaoDG.jl` couples Faraday's law with the Dedner Generalised Lagrange Multiplier (GLM) formulation:

$$\frac{\partial \mathbf{B}}{\partial t} = -\nabla \times \mathbf{E} - \nabla \psi$$
$$\frac{\partial \psi}{\partial t} = -c_h^2 \nabla \cdot \mathbf{B} - \frac{c_h^2}{c_p^2} \psi$$

where:
- $\psi$ is the scalar divergence cleaning potential.
- $c_h$ is the hyperbolic propagation speed of divergence errors.
- $c_p$ controls the parabolic damping rate $\sigma = c_h^2 / c_p^2$.

Any spurious magnetic monopoles are radiated away to the domain boundaries at speed $c_h$ while simultaneously decaying exponentially in time.

---

## 5. Subcycled Faraday Stepper

Dispersive whistler waves have quadratic dispersion:
$$\omega_{\text{whistler}} \approx \frac{k^2 d_i v_A}{1 + k^2 d_e^2}$$

This imposes a severe time-step restriction $\Delta t_B \propto \Delta x^2$. To prevent this from slowing down the expensive 5D Vlasov advection, Faraday's law is subcycled with $N_{\text{sub}}$ steps per ion macro step $\Delta t$:

$$\Delta t_B = \frac{\Delta t}{N_{\text{sub}}}$$

This decouples the whistler CFL restriction from the kinetic ion time step.

### 5.1 Coupling the field and particle updates

The hybrid steppers (`ssp_rk3_hybrid_step*!`, `ssp_rk2_lowstorage_hybrid_step*!`) split the system
$U = (f, \mathbf{B})$ into two sub-flows and compose them with Strang splitting:

$$U^{n+1} = \Phi_B\!\left(\tfrac{\Delta t}{2}\right) \circ \Phi_A(\Delta t) \circ \Phi_B\!\left(\tfrac{\Delta t}{2}\right) U^n,$$

- $\Phi_A$: the Vlasov equation with $\mathbf{B}$ frozen. $\mathbf{E}$ is recomputed from Ohm's law with
  the moments of the current $f$ at **every** RK stage, so the SSP-RK3 or SSP-RK2 stages are consistent;
- $\Phi_B$: Faraday/GLM with the ion moments frozen, integrated by the SSP-RK3 subcycler with
  $\lceil N_\text{sub}/2 \rceil$ substeps per half step. A substep never exceeds $\Delta t / N_\text{sub}$.

The same composition drives the multi-species, IMEX and LTS hybrid steps; only $\Phi_A$ differs. The composition is **second order** in $\Delta t$. The measured orders are in
[Numerical Verification](numerical_verification.md) §9. Earlier versions advanced $\mathbf{B}$ over a
whole sub-interval after every Vlasov stage; that interleaving was first order.

With the CGL closure, the advance of the double-adiabatic invariants $P_\parallel B^2/n^3$ and
$P_\perp/(nB)$ by the electron velocity is a third sub-flow $\Phi_P$, with the ion moments and
$\mathbf{B}$ frozen and SSP-RK2 inside. It is composed symmetrically:

$$U^{n+1} = \Phi_P\!\left(\tfrac{\Delta t}{2}\right)\Phi_B\!\left(\tfrac{\Delta t}{2}\right)\Phi_A(\Delta t)\Phi_B\!\left(\tfrac{\Delta t}{2}\right)\Phi_P\!\left(\tfrac{\Delta t}{2}\right) U^n,$$

with fresh moments before each $\Phi_P$ half step. This keeps the step second order in the pressures
too. Before Phase 14 M74 the pressures took one forward-Euler step at the end of the step: first
order in $P_\parallel, P_\perp$, and in 2D also in $f$ and $\mathbf{B}$, through Ohm's law.

---

## 6. Zhang–Shu Positivity Limiter

Near strong shocks and current sheets, high-order polynomial interpolations can produce small negative values ($f < 0$). To enforce physical positivity while strictly conserving total ion mass, the cell-averaged distribution $\bar{f}$ is preserved, and nodal values are scaled toward $\bar{f}$:

$$\theta = \min\left(1, \frac{\bar{f} - \epsilon}{\bar{f} - f_{\min}}\right)$$
$$f^*(\xi) = \theta (f(\xi) - \bar{f}) + \bar{f}$$

Because $\int (f^* - \bar{f}) \, d\mathbf{x} d\mathbf{v} = 0$, ion mass is conserved to machine precision ($< 10^{-14}$) while ensuring $f^*(\xi) \ge \epsilon \ge 0$ everywhere.

---

## 7. Cross-Species Coulomb Collisions

`CoulombCollisionOperator` couples distinct species through the test-particle
friction–diffusion operator

$$\partial_t f_\alpha = \sum_{\beta \neq \alpha} \nabla_{\mathbf{v}} \cdot
\left[ \nu_{\alpha\beta}(v) \left( (\mathbf{v} - \mathbf{u}_\beta) f_\alpha
+ \frac{T_\beta}{m_\alpha} \nabla_{\mathbf{v}} f_\alpha \right) \right],$$

$$\nu_{\alpha\beta}(v) = \nu_0\, \frac{n_\beta Z_\alpha^2 Z_\beta^2 \ln\Lambda}
{m_\alpha^2 \left( \lvert \mathbf{v}-\mathbf{u}_\beta \rvert^2
+ v_{\text{cut}}^2 + v_{\text{th},\beta}^2 \right)^{3/2}},$$

i.e. each species relaxes against the *other* species' flow and temperature.
Intra-species isotropization is left to the Dougherty operator, so the two
operators can be composed (each is Strang-split with the Vlasov step independently).

### Discretisation

The flux $\mathbf{F} = \nu_{\alpha\beta}\,( (\mathbf{v}-\mathbf{u}_\beta) f
+ (T_\beta/m_\alpha) \nabla_{\mathbf{v}} f )$ is differenced in the DG weak form

$$\partial_t f_\alpha\big|_i = \sum_{d} \frac{2}{\Delta v_d}
\left[ \sum_m D^{\text{weak}}_{i_d m} F_d(m)
+ \hat{F}_d\, w_i^{-1} \right],$$

with the BR2/SIPG face flux
$\hat{F}_d = \tfrac12 (F_d^{\text{in}} + F_d^{\text{out}})
- \sigma \nu_{\alpha\beta} (T_\beta/m_\alpha) [f]/\Delta v_d$ across velocity
blocks and the no-flux condition $\hat F_d = 0$ at the velocity-space boundary.
The volume term telescopes, so mass is conserved by construction; the face flux
supplies the inter-block consistency and the jump penalty that couples
neighbouring velocity blocks.

### Conservation and the H-theorem

Because mass is conserved per species, momentum only globally and energy only
globally, the operator can exchange energy between species (temperature
equilibration).  The residual discretisation error is removed by a
minimum-norm projection in the $f_{M,\alpha}$-weighted $L^2$ norm,

$$\delta R_\alpha = \left(\lambda_0^\alpha + \boldsymbol{\mu}\cdot\mathbf{v}
+ \mu_2 v^2\right) f_{M,\alpha},$$

where the five coefficients follow from one $4\times4$ symmetric Gram solve per
spatial node: mass is constrained per species, momentum and energy only in sum,
which is precisely what allows $\sum_\alpha \int \tfrac12 m_\alpha v^2 \delta R_\alpha = 0$
while $\int \tfrac12 m_\alpha v^2 \delta R_\alpha \neq 0$ for an individual species.
The correction is the discrete analogue of the entropy-preserving field-particle
term and keeps mass, momentum and energy at the $10^{-13}$ level relative to the
operator scale.  Entropy production is positive for each pair, so the total
kinetic entropy is non-decreasing.

### Equilibration rate

For two Maxwellian species with equal mass and density, linearising the energy
moment of the operator gives

$$\frac{d}{dt}(T_\alpha - T_\beta) = -\frac{4}{3}\, m_\alpha
\langle \nu_{\alpha\beta} c^2 \rangle_{\alpha}\,
\frac{T_\alpha - T_\beta}{\bar{T}} + \mathcal{O}\big((T_\alpha-T_\beta)^2\big),$$

with $\langle \cdot \rangle_\alpha$ the Maxwellian average of species $\alpha$.
At $\Delta t = 10^{-4}$, $\nu_0 = 10$ and 24 GLL nodes per velocity direction the
discrete operator reproduces this rate to 4.4% (see `test/test_coulomb_collisions.jl`).

The step is explicit and stiff: the SIPG penalty and the velocity-block
structure limit $\Delta t$ to roughly $\Delta t\,\nu_{\alpha\beta} \lesssim 10^{-3}$
for $\sigma = 2$.  Use `n_sub` (or a smaller Strang sub-step) when the local
collision frequency is larger.

## 8. Collisional E-Region Hybrid Model (BGK Ions and Quasineutral Electrons)

In the collisional E-region ionosphere (e.g., Farley–Buneman waves, following Rojas & Hysell, 2021),
ions collide frequently with a cold, dense neutral background $(\mathbf u_n, T_n)$ via the fixed-neutral
BGK operator

$$\left(\frac{\partial f_i}{\partial t}\right)_{\mathrm{BGK}}
= -\nu_{in}\Bigl(f_i(\mathbf x, \mathbf v, t) - n_i(\mathbf x, t)\,M_n(\mathbf v; T_n, \mathbf u_n)\Bigr),$$

where the normalized neutral Maxwellian $M_n$ is scaled per spatial element by discrete GLL
velocity quadrature ($\sum w_v M_n = 1$) so that local ion density $n_i$ is conserved to machine
precision while ion momentum and temperature relax toward $(\mathbf u_n, T_n)$.

### Projection-Exponential ETD2RK Integrator

Because $\nu_{in}$ can exceed $\Omega_{ci}$ and explicit relaxation restricts
$\Delta t\,\nu_{in} \lesssim 10^{-3}$, the BGK linear operator $\mathcal C_{\mathrm{BGK}}[f] = -\nu_{in}(I - P)f$
uses the idempotent projection $P f = n[f] M_n$ ($P^2 = P$). Since $(I - P)^k = I - P$ for all $k \ge 1$,
every exponential integrator function evaluates analytically per cell without linear solves or extra
phase-space memory registers for arbitrary $z = \nu_{in}\Delta t \ge 0$:

$$e^{-\Delta t \mathcal L} y = e^{-z} y + (1 - e^{-z}) P y, \qquad
\varphi_k(-z(I - P)) y = \varphi_k(-z) y + \Bigl(\frac{1}{k!} - \varphi_k(-z)\Bigr) P y,$$

with bounded positive coefficients $e^{-z}$, $\varphi_1(-z) = (1 - e^{-z})/z$, and
$\varphi_2(-z) = (1 - \varphi_1(-z))/z \in (0, 1/2]$:

$$f^{(1)} = e^{-z} f^n + \varphi_1(-z) d_1 + \Bigl[(1 - e^{-z}) n[f^n] + (1 - \varphi_1(-z)) n[d_1]\Bigr] M_n, \quad d_1 = \Delta t\,\mathcal N(f^n),$$
$$f^{n+1} = f^{(1)} - \varphi_2(-z(I-P)) d_1 + \varphi_2(-z(I-P)) d_2, \quad d_2 = \Delta t\,\mathcal N(f^{(1)}).$$

Because every scalar weight is strictly bounded in $[0, 1]$ with zero $\mathcal O(z)$ amplification,
local density is conserved to near round-off across $z \in [0, 10^{12}]$ in `Float64` ($z \in [0, 10^4]$ in
`Float32`) with `apply_limiter = false`, positivity holds on pure relaxation ($\mathcal N = 0$, $e^{-z} > 0$),
and steady-state drift at $\nu_{in}\Delta t = 0.2$ (over $\nu_{in} t = 10$) through stiff regimes reproduces the
analytic collisional ion Pedersen/Hall velocity. At stiff
$\nu_{in}\Delta t \gtrsim 10$ near the advection CFL, outgoing DG Vlasov fluxes on sparsely populated
tail blocks ($M_n \approx 0$) can yield small negative block cell means that `apply_limiter = true`
clamps at a small mass-conservation cost; pass `apply_limiter = false` for exact mass conservation
and full second-order temporal convergence.

### Collisional Electron Mobility and Quasineutral Potential

Inertialess electrons satisfy steady collisional force balance against the neutral wind,

$$-\alpha_e(\mathbf u_e - \mathbf u_n) - (\mathbf u_e - \mathbf u_n)\times\mathbf B
= \mathbf E + \mathbf u_n\times\mathbf B + \frac{\nabla P_e}{n},
\qquad \alpha_e = \frac{m_e}{m_i}\,\nu_{en} > 0,$$

giving $\mathbf E = -\mathbf u_e\times\mathbf B - \nabla P_e/n - \alpha_e(\mathbf u_e - \mathbf u_n)$
in Generalized Ohm's law, and equivalently the $3\times 3$ mobility tensor inverse
$\mathbf u_e = \mathbf u_n - \boldsymbol\mu_e(\mathbf B,\alpha_e)\mathbf F$ capturing parallel
($1/\alpha_e$), Pedersen ($\alpha_e/(\alpha_e^2 + B^2)$), and Hall ($B/(\alpha_e^2 + B^2)$)
transport.

Under the electrostatic quasineutral closure $\mathbf E = \mathbf E_0 - \nabla\phi$, imposing
$\nabla\cdot\mathbf J = \nabla\cdot[n(\mathbf u_i - \mathbf u_e)] = 0$ produces the variable-coefficient
anisotropic elliptic equation

$$-\nabla\cdot\bigl(n\,\boldsymbol\mu_e(\mathbf B,\alpha_e)\,\nabla\phi\bigr)
= -\nabla\cdot\Bigl[n\bigl(\mathbf u_i - \mathbf u_n
+ \boldsymbol\mu_e(\mathbf B,\alpha_e)\,\mathbf F_0\bigr)\Bigr],
\qquad \mathbf F_0 = \mathbf E_0 + \mathbf u_n\times\mathbf B + \frac{\nabla P_e}{n},$$

which is discretized in $C^0$ periodic GLL weak form (nonsymmetric when $\mathbf B \ne 0$ and $n$ or
$\mathbf B$ varies) and solved on CPU with `Krylov.gmres!`
left-preconditioned by a constant-coefficient periodic spectral Poisson operator in 2D/3D (and
closed-form periodic GLL quadrature with DG SBP-SAT pressure gradient in 1D).
