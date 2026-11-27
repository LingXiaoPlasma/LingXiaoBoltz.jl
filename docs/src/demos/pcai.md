# Proton Cyclotron Anisotropy Instability

This tutorial runs the **proton cyclotron anisotropy instability (PCAI)**: a uniform
Bi-Maxwellian proton plasma with $T_\perp > T_\parallel$ in a guide field, unstable to a
parallel-propagating left-hand electromagnetic ion-cyclotron wave. It is the LingXiaoBoltz counterpart
of the FLEKS `tests/pcai` deck.

The instability converts perpendicular thermal energy into magnetic wave energy, so it exercises
the parts of the model that the Alfvén-wave and shock demos do not: an anisotropic kinetic
distribution, the Hall term at $k d_i \sim 0.6$, and self-consistent wave growth over six
e-foldings.

---

## 1. Physical setup

| Parameter | Value |
| :--- | :--- |
| $\beta_\parallel = 2T_\parallel/B_0^2$ | 1 |
| $T_\perp/T_\parallel$ | 3 |
| $kd_i$ | $2\pi/10.5 = 0.598$ |
| $T_e$ | 0 (cold fluid electrons) |
| seed $\delta B_\perp/B_0$ | $10^{-4}$ |

In hybrid units ($v_A = \Omega_{ci} = d_i = m_i = 1$, $n_0 = B_0 = 1$) this is
$T_\parallel = 0.5$, $T_\perp = 1.5$. The simulation box holds exactly one wavelength, so a single
Fourier mode is measured.

This is the FLEKS `tests/pcai` configuration:

| | FLEKS | this demo |
| :--- | :--- | :--- |
| $\beta_\parallel$, $T_\perp/T_\parallel$, $kd_i$ | 1, 3, 2π/10.5 | 1, 3, 2π/10.5 |
| $T_e$ | $T_\parallel = 54.2$ eV (adiabatic) | 0 (isothermal) |
| $\Delta t\,\Omega_{ci}$ | 0.01 | 0.02 |
| seed | particle noise, $\approx 10^{-2}$ (4000 particles/cell) | counter-propagating ($\pm k$) LH eigenmodes, $10^{-4}$ |
| run length | $t\,\Omega_{ci} = 80$ | $t\,\Omega_{ci} = 90$ |

The seed sets the time axis: $10^{-4}$ is two e-foldings ($28\,\Omega_{ci}^{-1}$) below the PIC
noise floor, so FLEKS saturates near $t = 40$ while the same instant here is still linear. The demo
therefore runs to $t = 90$ to reach and pass saturation. The electron temperature makes no
difference here — a parallel-propagating transverse mode is nearly incompressible, so the pressure
term in Ohm's law is never exercised (verified: $T_e = 0$ and $T_e = 0.5$ give the same answer to
five digits).

**Why the seed superposes both $\pm k$ left-hand eigenmodes.** FLEKS seeds this mode from particle
noise (`frac = 0`), which excites both the forward-propagating ($+k$) and backward-propagating
($-k$) left-hand ion-cyclotron waves equally; a noiseless Vlasov code has no thermal shot noise.
Two physical requirements govern the explicit seed:

1. **Matching the Alfvén velocity perturbation:** Seeding only $\delta\mathbf B_\perp$ also excites
   the stable whistler branch at the same $k$, and $|\delta B_\perp|$ then beats instead of growing
   exponentially. Each travelling left-hand mode must carry its ideal-Alfvén velocity perturbation
   ($\delta\mathbf u_\perp^{(+)} = -\delta\mathbf B_\perp^{(+)}$ for $+k$, and
   $\delta\mathbf u_\perp^{(-)} = +\delta\mathbf B_\perp^{(-)}$ for $-k$).
2. **Seeding both propagation directions ($\pm k$):** A left-hand ion-cyclotron wave with
   $\omega_r < \Omega_{ci}$ satisfies the cyclotron resonance condition
   $\omega_r - k_\parallel v_x = \Omega_{ci}$, so the $+k$ wave resonates **only** with left-moving
   ions ($v_{\rm res}^{(+)} = -(\Omega_{ci} - \omega_r)/k \approx -0.70\,v_A < 0$), whereas the
   $-k$ wave resonates **only** with right-moving ions ($v_{\rm res}^{(-)} = +(\Omega_{ci} - \omega_r)/k \approx +0.70\,v_A > 0$).
   Seeding only $+k$ in a noiseless Vlasov solver leaves the entire $v_x > 0$ half of the
   distribution un-scattered and stalls the volume-averaged anisotropy at $T_\perp/T_\parallel \approx 2.62$.
   Superposing both $+k$ and $-k$ left-hand eigenmodes with equal amplitude $\epsilon/\sqrt{2}$
   (preserving the total initial RMS $|\delta B_\perp|/B_0 = \epsilon$):

$$\delta B_y = \sqrt{2}\,\epsilon\cos kx, \quad \delta B_z = 0, \qquad
\delta u_y = 0, \quad \delta u_z = -\sqrt{2}\,\epsilon\sin kx,$$

excites both counter-propagating left-hand waves, forms a genuine standing wave pattern, and
scatters both $v_x < 0$ and $v_x > 0$ resonant ions down to the marginal-stability threshold.

## 2. Linear theory

For parallel propagation the instability is the left-hand ion-cyclotron mode. The reference growth
rate at these parameters is

$$\gamma/\Omega_{ci} = 0.1621, \qquad \omega_r/\Omega_{ci} = 0.5805,$$

from the kinetic dispersion solver `PlasmaBO.jl` and
matching the value quoted in the FLEKS deck ($\gamma/\Omega_{ci} = 0.162$, *Key Notes in Plasma
Physics* §30.8.1). The test harness asserts this agreement before any deck gate uses it.

Because the wave energy comes out of the perpendicular pressure, the instability also relaxes the
anisotropy, and the magnetic energy growth must be balanced by the drop in kinetic energy — both
are plotted.

## 3. Running the demo

```julia
using LingXiaoBoltz
using KernelAbstractions

# 8 elements, 12x8x8 velocity blocks, fourth-order DG (P = 4)
sim = setup_pcai_demo(Nx = 8, Nv = (12, 8, 8), P = 4, beta_par = 1.0, anisotropy = 3.0)

# 4500 steps of dt = 0.02 give t = 90: linear growth, saturation at t ≈ 58, and 32 more
# Omega_ci^-1 of the saturated state
res = run_demo_pcai(n_steps = 4500, dt = 0.02)
```

or directly:

```bash
julia --project=. examples/demo_pcai.jl
```

The velocity box is $\pm 5\,v_{thi}$ in the perpendicular directions: at $\pm 4$ the discrete
Bi-Maxwellian loses 9 % of $T_\perp$ to truncation and the measured anisotropy is 2.74 rather
than 3.0, which changes the growth rate.

## 4. Results

![Proton cyclotron anisotropy instability](../assets/figures/fig_demo_pcai.png)

*Proton cyclotron anisotropy instability at $\beta_\parallel = 1$, $T_\perp/T_\parallel = 3$,
$kd_i = 2\pi/10.5$. (a) The transverse ion velocity $u_y(x,t)$: the counter-propagating modes grow
and saturate into a standing wave pattern. (b) Total ion velocity and (d) **total transverse
magnetic field** $\sqrt{\langle B_y^2+B_z^2\rangle}$ grow at the linear-theory rate up to
$t \approx 45$ and then saturate at $\delta B_\perp/B_0 \approx 0.25$. (c) Pressure anisotropy: it
starts at 3.0, relaxes to 1.84 at saturation ($t \approx 58$), and settles at 1.87 — right above
the marginal value 1.80 that the linear solver predicts for this $k$. The dashed lines in (b) and
(d) are the linear-theory slope, drawn while it is within a factor three of the data.*

| Quantity | Value |
| :--- | :--- |
| $|\delta B_\perp|/B_0$ | $1.0\times10^{-4}$ → peak $2.48\times10^{-1}$ at $t = 59$ |
| complex-mode fit, $t \in [6,28]$: $\gamma/\Omega_{ci}$ | $0.1619$ |
| complex-mode fit, $t \in [6,28]$: $\omega/\Omega_{ci}$ | $0.5796$ |
| linear theory: $(\gamma,\omega)/\Omega_{ci}$ | $(0.1621, 0.5805)$ |
| $T_\perp/T_\parallel$ | 2.999 → min 1.837 → 1.873 |
| marginal anisotropy at this $k$ | 1.80 (PlasmaBO) |
| total energy at the peak | within $0.3\,\%$ of the initial value |
| polarisation | left-hand only (right-hand amplitude at round-off) |
| grid | $N_x = 8$, $N_v = (12,8,8)$, $P = 4$ |
| cost | ≈ 2 min on one core |

The fit uses the **complex** $A_+ = \langle B_y+iB_z\rangle_k$ coefficient, not just its magnitude.
That checks both the growth rate and the oscillation frequency, and avoids the small bias caused by
fitting a non-negative envelope. The isotropic control with the same seed does **not** grow
(amplitude ratio 0.28), so the growth is the physical instability and not a numerical artefact.

## 5. Verification and numerical robustness

### 5.1 The linear stage is a quantitative solver test

The meaningful linear measurement is the **complex** single-mode coefficient, not the envelope
alone. With $A_+ = \langle B_y+iB_z\rangle_k$ we obtain, for the default $P=4$ run,
$\gamma/\Omega_{ci} = 0.1619$ and $\omega/\Omega_{ci} = 0.5796$ over $t\in[6,28]$, compared with
$(0.1621, 0.5805)$ from PlasmaBO. A scan of the initial anisotropy gives the same trend as the
dispersion solver:

| $T_\perp/T_\parallel$ | $\gamma_{\rm sim}$ | $\gamma_{\rm ref}$ | $\omega_{\rm sim}$ | $\omega_{\rm ref}$ |
| :--- | :--- | :--- | :--- | :--- |
| 2.0 | 0.0305 | 0.0296 | 0.4694 | 0.4741 |
| 2.5 | 0.0981 | 0.0996 | 0.5287 | 0.5338 |
| 3.0 | 0.1604 | 0.1621 | 0.5764 | 0.5806 |
| 4.0 | 0.2633 | 0.2689 | 0.6465 | 0.6514 |

The field operator was also checked separately with frozen zero ion velocity: it returns the
expected $\omega=-k^2$ branch. That test is only an Ohm/Faraday check; it is not a substitute for
the full kinetic PCAI dispersion test.

### 5.2 Saturation and the role of counter-propagating ($\pm k$) modes

The saturated field is measured with the complete transverse RMS
$\sqrt{\langle B_y^2+B_z^2\rangle}$, peaking at $|\delta B_\perp|/B_0 \approx 0.248$ at $t=59$.

In a noiseless Vlasov simulation, the nonlinear saturation level depends critically on whether
both propagation directions ($\pm k$) are seeded:

| Seed configuration | Resonant velocity population | Peak $|\delta B_\perp|/B_0$ | Saturated $T_\perp/T_\parallel$ (min → end) |
| :--- | :--- | :--- | :--- |
| Unidirectional ($+k$ only, `counter_propagating = false`) | $v_x \approx -0.70\,v_A$ only ($v_x > 0$ un-scattered) | $0.111$ ($t = 52$) | $2.624 \to 2.730$ |
| Counter-propagating ($\pm k$, default `counter_propagating = true`) | Both $v_x \approx -0.70\,v_A$ and $v_x \approx +0.70\,v_A$ | $0.248$ ($t = 59$) | $1.837 \to 1.873$ |

With both $\pm k$ left-hand modes present (as occurs naturally in hybrid-PIC codes seeded by
isotropic particle noise), both halves of the parallel velocity distribution undergo resonant
pitch-angle scattering, and the pressure anisotropy relaxes to $T_\perp/T_\parallel \approx 1.84$–$1.87$,
matching the marginal-stability threshold $1.80$ predicted by `PlasmaBO` (and the empirical threshold
$A \approx 1 + S/\beta_\parallel^{0.4} \approx 2$ used in hybrid-PIC benchmarks).

### 5.3 A low-order long-time numerical instability was found

Extending the low-order $P=3$ run beyond the usual demo window exposed a late numerical instability:
after $t\approx100$ the total energy grows, and near $t\approx190$ a second burst of field growth
appears with a rapid anisotropy drop. This is **not** evidence for a new physical instability. In
particular, increasing the polynomial order removes it:

| run | late-time result |
| :--- | :--- |
| $P=3$, limiter off | energy drift $+7\,\%$ and a second burst by $t=200$ |
| $P=3$, Zhang–Shu limiter on | burst suppressed, but energy drift $-6.2\,\%$ by $t=100$ |
| $P=4$, same $N_v=(16,10,10)$ | stable to $t=140$, energy drift $-0.56\,\%$ |
| $P=4$, $N_v=(12,8,8)$ | stable to $t=200$, energy drift $-1.71\,\%$ |

The default demo therefore uses $P=4$. This is a numerical-robustness choice, not a claim that
$P=3$ gives the wrong linear dispersion: the linear fits at $P=3$ and $P=4$ are both close to the
reference root. It also means that a long $P=3$ run should not be used to infer a second physical
relaxation stage. Turning on the positivity limiter is not a free fix, because it changes the
energy budget significantly on smooth distributions.

A final measurement caution: a Fourier spectrum evaluated directly on a small GLL grid can contain
high-$k$ content from the piecewise-polynomial representation itself. Such a peak is not, by
itself, proof of a physical grid-mode instability; the energy history and the actual spatial
profile must be checked as well.

The CI gate (`pcai: proton cyclotron anisotropy instability`) asserts the linear growth and frequency, polarisation, energy and the
isotropic control. A separate field/equilibrium testset checks the field operator and preservation
of a uniform anisotropic equilibrium at $P=4$.

## 6. Reproducing

```bash
julia --project=. examples/demo_pcai.jl                    # run and print the diagnostics
julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["physics"])' # PCAI gate in test suite
julia --project=docs docs/generate_deck_figures.jl         # regenerate this figure
```

The corresponding CI gate in `test/test_physics.jl` asserts the growth rate
against the PlasmaBO/FLEKS value, the exponential fit quality, the left-hand polarisation, the
anisotropy relaxation, the total-energy drift and the isotropic control.
