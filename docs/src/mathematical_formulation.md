# Mathematical Formulation

`VlasovDG.jl` solves the kinetic-ion / fluid-electron hybrid plasma equations using high-order Discontinuous Galerkin (DG) methods formulated with nodal Gauss-Lobatto-Legendre (GLL) tensor-product bases.

---

## 1. Nodal GLL Basis & SBP Properties

Each physical element in physical and velocity space is mapped to the canonical reference cube $[-1, 1]^d$. On $[-1, 1]$, we employ polynomial interpolation of degree $p=3$ using $N_p = p+1 = 4$ Gauss-Lobatto-Legendre quadrature points:

$$\xi \in \left\{ -1, -\frac{1}{\sqrt{5}}, \frac{1}{\sqrt{5}}, 1 \right\}$$

Quadrature weights satisfy:
$$w \in \left\{ \frac{1}{6}, \frac{5}{6}, \frac{5}{6}, \frac{1}{6} \right\}, \qquad \sum_{j=1}^4 w_j = 2$$

### Summation-By-Parts (SBP) Operators
Because the quadrature nodes coincide with the interpolation nodes (collocated discretization), the mass matrix is strictly diagonal:
$$M_{ij} = w_i \delta_{ij}$$

The differentiation matrix $D_{ij} = \ell_j'(\xi_i)$ satisfies the discrete integration-by-parts / SBP identity:
$$M D + D^T M = B = \operatorname{diag}(-1, 0, 0, 1)$$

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

### 3.1 Electron pressure closures (`electron_model`)

The closure is selected when the grid is allocated (`Simulation(...; electron_model = ...)`)
and is carried through every stepper as a keyword argument.

| `electron_model` | Pressure term in Ohm's law | Storage |
| :--- | :--- | :--- |
| `:isothermal` (default) | $-\dfrac{T_e}{n}\nabla n$ | scalar `Te`, no extra arrays |
| `:pe` | $-\dfrac{1}{n}\nabla P_e$ | `fields.Pe` array |
| `:cgl` | $-\dfrac{1}{n}\nabla\cdot\mathbf{P}_e$ | `fields.Pe_par`, `fields.Pe_perp` |
| `:inertial` | reserved (raises `ArgumentError`) | — |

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

---

## 4. Hyperbolic Dedner GLM Divergence Cleaning

In multi-dimensional simulations ($d \ge 2$), numerical truncation errors can generate non-zero magnetic divergence ($\nabla \cdot \mathbf{B} \neq 0$). `VlasovDG.jl` couples Faraday's law with the Dedner Generalised Lagrange Multiplier (GLM) formulation:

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

This decouples the whistler CFL restriction from the kinetic ion time step with zero loss of kinetic accuracy.

---

## 6. Zhang–Shu Positivity Limiter

Near strong shocks and current sheets, high-order polynomial interpolations can produce small negative values ($f < 0$). To enforce physical positivity while strictly conserving total ion mass, the cell-averaged distribution $\bar{f}$ is preserved, and nodal values are scaled toward $\bar{f}$:

$$\theta = \min\left(1, \frac{\bar{f} - \epsilon}{\bar{f} - f_{\min}}\right)$$
$$f^*(\xi) = \theta (f(\xi) - \bar{f}) + \bar{f}$$

Because $\int (f^* - \bar{f}) \, d\mathbf{x} d\mathbf{v} = 0$, ion mass is conserved to machine precision ($< 10^{-14}$) while ensuring $f^*(\xi) \ge \epsilon \ge 0$ everywhere.
