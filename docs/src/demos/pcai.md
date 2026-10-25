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

# 2000 steps of dt = 0.02 give t = 40, i.e. about 6.5 e-foldings
res = run_demo_pcai(n_steps = 2000, dt = 0.02)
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
$kd_i = 2\pi/10.5$. (a) The transverse ion velocity $u_y(x,t)$: the wave grows and the stripes tilt
as the mode rotates. (b) Total ion velocity, (c) pressure-anisotropy relaxation from 3.0 towards
isotropy, (d) transverse magnetic field. The dashed lines in (b) and (d) are the linear-theory
slope $\gamma/\Omega_{ci} = 0.1621$ anchored at $t = 0$.*

| Quantity | Value |
| :--- | :--- |
| $|\delta B_\perp|/B_0$, initial → final | $7.1\times10^{-5} \to 2.6\times10^{-2}$ |
| effective rate over $t \in [0,40]$ | 0.148 |
| linear-window fit (deck, $t \in [6,28]$) | $0.1547$ |
| linear theory | $0.1621$ |
| $T_\perp/T_\parallel$, initial → final | 2.999 → 2.895 |
| left/right polarisation amplitude ratio | $<10^{-13}$ (pure left-hand mode) |
| grid | $N_x = 8$, $N_v = (16,10,10)$, $P = 3$ |
| cost | ≈ 1.5 min on one core |

The measured growth rate is 4.6 % below theory in the linear window. The discrepancy is a mix of
the finite velocity resolution (the cyclotron resonance sits at $v_\parallel \approx -1\,v_{thi}$)
and the slow initial transient; the isotropic control with the same seed does **not** grow
(amplitude ratio 0.28 over the same window), so the growth is the physical instability and not a
numerical artefact.

## 5. Reproducing

```bash
julia --project=. examples/demo_pcai.jl                    # run and print the diagnostics
julia --project=. test/physics/run_full.jl                 # PCAI gate at full resolution
julia --project=docs docs/generate_deck_figures.jl         # regenerate this figure
```

The corresponding CI gate is `M82 pcai` in `test/test_physics.jl`: it asserts the growth rate
against the PlasmaBO/FLEKS value, the exponential fit quality, the left-hand polarisation, the
anisotropy relaxation, the total-energy drift and the isotropic control.
