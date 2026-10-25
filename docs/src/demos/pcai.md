# Proton Cyclotron Anisotropy Instability

This tutorial runs the **proton cyclotron anisotropy instability (PCAI)**: a uniform
Bi-Maxwellian proton plasma with $T_\perp > T_\parallel$ in a guide field, unstable to a
parallel-propagating left-hand electromagnetic ion-cyclotron wave. It is the VlasovDG counterpart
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

This is the FLEKS `tests/pcai` configuration; the two runs differ only in the seed and the time step:

| | FLEKS | this demo |
| :--- | :--- | :--- |
| $\beta_\parallel$, $T_\perp/T_\parallel$, $kd_i$ | 1, 3, 2π/10.5 | 1, 3, 2π/10.5 |
| $\Delta t\,\Omega_{ci}$ | 0.01 | 0.02 |
| seed | particle noise, $\approx 10^{-2}$ (600 particles/cell) | explicit eigenmode, $10^{-4}$ |
| run length | $t\,\Omega_{ci} = 40$ | $t\,\Omega_{ci} = 90$ |

That seed difference is what sets the time axis: 1e-4 is two e-foldings ($28\,\Omega_{ci}^{-1}$)
below the PIC noise floor, so the FLEKS run is already saturated at $t=40$ while the same
instant here is still linear. The demo therefore runs to $t = 90$ to reach and pass saturation.

**Why the seed is not just a magnetic perturbation.** FLEKS seeds this mode from particle noise
(`frac = 0`); a Vlasov code has none. Seeding only $\delta\mathbf B_\perp$ also excites the stable
whistler branch at the same $k$, and $|\delta B_\perp|$ then beats instead of growing
exponentially. The demo seeds the eigenmode instead:

$$\delta B_y = \epsilon\cos kx, \quad \delta B_z = \epsilon\sin kx, \qquad
\delta u_y = -\epsilon\cos kx, \quad \delta u_z = -\epsilon\sin kx,$$

i.e. the ideal-Alfvén polarisation relation $\delta\mathbf u_\perp = -\delta\mathbf B_\perp$ with a
consistent left-hand rotation sense. Both the thermal anisotropy and the drift are imposed when
filling $f$, so the initial state is a genuine linearly polarised eigenmode.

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
using VlasovDG
using KernelAbstractions

# 8 elements, 16x10x10 velocity blocks, beta_par = 1, T_perp/T_parallel = 3
sim = setup_pcai_demo(Nx = 8, Nv = (16, 10, 10), beta_par = 1.0, anisotropy = 3.0)

# 4500 steps of dt = 0.02 give t = 90: linear growth, saturation at t ≈ 53, and 37 more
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
$kd_i = 2\pi/10.5$. (a) The transverse ion velocity $u_y(x,t)$: the wave grows, then saturates into
a standing pattern. (b) Total ion velocity and (d) transverse magnetic field grow at the
linear-theory rate up to $t \approx 45$ and then saturate at $\delta B_\perp/B_0 \approx 7\,\%$.
(c) Pressure anisotropy: it starts at 3.0, dips to 2.60 at saturation, rebounds to 2.69, and stays
well above the marginal value 1.80 that the linear solver predicts for this $k$. The dashed lines
in (b) and (d) are the linear-theory slope, drawn while it is within a factor three of the data.*

| Quantity | Value |
| :--- | :--- |
| $|\delta B_\perp|/B_0$ | $7.1\times10^{-5}$ → peak $7.5\times10^{-2}$ at $t = 53$ |
| linear-window fit (deck, $t \in [6,28]$) | $0.1547$ |
| linear theory | $0.1621$ (4.6 % above the fit) |
| $T_\perp/T_\parallel$ | 2.999 → min 2.603 → 2.686 |
| marginal anisotropy at this $k$ | 1.80 (PlasmaBO) |
| total energy at the peak | $-1.3\,\%$ of the initial value |
| polarisation | left-hand only (right-hand amplitude at round-off) |
| grid | $N_x = 8$, $N_v = (16,10,10)$, $P = 3$ |
| cost | ≈ 2 min on one core |

The linear growth is 4.6 % below theory. The discrepancy is a mix of the finite velocity
resolution (the cyclotron resonance sits at $v_\parallel \approx -1\,v_{thi}$) and the initial
transient; the isotropic control with the same seed does **not** grow (amplitude ratio 0.28), so
the growth is the physical instability and not a numerical artefact.

## 5. Why the anisotropy stops at 2.6

The linear solver says this plasma is unstable for any $T_\perp/T_\parallel > 1.80$ at
$kd_i = 0.598$, so a naive expectation is that the run relaxes all the way to 2. The demo does not:

- the wave saturates at $\delta B_\perp/B_0 \approx 7\,\%$, consistent with the trapping estimate
  $\delta B/B_0 \sim (\gamma/kv_\perp)^2 \approx 0.04$–$0.07$, and then decays slightly;
- the anisotropy bottoms out at 2.60 and rebounds to 2.69, still far above marginal.

This is **not** a velocity-resolution artefact: repeating the run with $N_v = (24,16,16)$
(2.4× the phase-space points) gives the same peak ($7.3\times10^{-2}$ at $t = 52$) and the same
minimum anisotropy (2.63). It is also not a missing wave spectrum: the box admits only harmonics of
the fundamental ($k = 2, 3, \ldots$ times $2\pi/10.5$), which are stable at this anisotropy, so a
broadband seed has nothing extra to grow into.

What is left is the single-mode saturation mechanism itself. Growth is driven by the local
gradient of $f$ at the cyclotron resonance, not by the global $T_\perp/T_\parallel$; once that
region is flattened the mode stops growing, while the bulk of the distribution is only weakly
scattered. The global anisotropy therefore stays high on the timescale of this run. FLEKS's figure
reaches $\approx 2$, which likely reflects its longer post-saturation history in units of the
scattering time (their noise seed means saturation happens near $t \approx 25$, leaving 15
$\Omega_{ci}^{-1}$ of relaxation inside the same $t_{\max}$). Settling this quantitatively — the
scattering time, and whether a longer run continues to 1.8 — is a study of its own and is not
claimed here.

**What this demo does validate** is therefore the linear stage: panels (b) and (d) show a clean
exponential at $0.155\,\Omega_{ci}^{-1}$ against the $0.1621$ theory over three decades of
amplitude, with left-hand polarisation and 1.3 % energy conservation. That is also what the CI gate
(`M82 pcai`) asserts.

## 6. Reproducing

```bash
julia --project=. examples/demo_pcai.jl                    # run and print the diagnostics
julia --project=. test/physics/run_full.jl                 # PCAI gate at full resolution
julia --project=docs docs/generate_deck_figures.jl         # regenerate this figure
```

The corresponding CI gate is `M82 pcai` in `test/test_physics.jl`: it asserts the growth rate
against the PlasmaBO/FLEKS value, the exponential fit quality, the left-hand polarisation, the
anisotropy relaxation, the total-energy drift and the isotropic control.
