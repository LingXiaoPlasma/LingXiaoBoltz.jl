# Ion Acoustic Wave in an Unmagnetised Hybrid Plasma

This tutorial runs a **hybrid-kinetic ion acoustic wave (IAW)**: kinetic ions, massless
isothermal electrons, and **no magnetic field**. It is the VlasovDG counterpart of the FLEKS /
Hybrid-VPIC `iaw` deck, and it isolates one term of the generalized Ohm's law.

Because $\mathbf B = 0$, the motional term $-\mathbf u\times\mathbf B$ and the Hall term
$(\mathbf J\times\mathbf B)/n$ both vanish identically. The only restoring force left is the
**electron pressure gradient**:

$$\mathbf E = -\frac{T_e}{n}\nabla n .$$

The wave is therefore purely electrostatic, and its damping is purely kinetic: ion Landau
damping. If the pressure term were missing, wrong by a factor two, or had the wrong sign, this
demo would show nothing (or a growing mode) — which is exactly why it is a good test.

---

## 1. Physical setup

The initial condition is the real part of the $+k$ eigenmode: a density perturbation with the
matching ion drift,

$$n(x) = n_0\left[1 + \epsilon\cos kx\right], \qquad
u_x(x) = c_s\,\epsilon\cos kx, \qquad f = n(x)\,g(v_x - u_x(x)),$$

with $\epsilon = 0.02$, $kd_i = 2\pi/16 = 0.393$, $T_e = 1$, $T_i = 1/3$ in hybrid units
($v_A = \Omega_{ci} = d_i = m_i = 1$). The isothermal closure gives

$$c_s = \sqrt{T_e/m_i} = 1, \qquad \frac{c_s}{v_{thi}} = \frac{1}{\sqrt{T_i}} = 1.73,$$

which is the FLEKS/Hybrid-VPIC ratio, so the linear damping rate can be compared directly.

Seeding the density **and** the matching drift matters: a pure density bump excites two
counter-propagating waves, and the complex mode amplitude then vanishes every half period instead
of decaying exponentially.

## 2. Dispersion relation

With massless isothermal electrons the quasi-neutral kinetic-ion dispersion relation is

$$1 + \frac{T_e}{T_i}\Big[1 + \zeta Z(\zeta)\Big] = 0, \qquad
\zeta = \frac{\omega}{\sqrt{2}\,k\sigma_i}, \qquad \sigma_i = \sqrt{T_i},$$

where $Z$ is the plasma dispersion function and $\sigma_i$ the Gaussian width of the ion
distribution. The fluid limit is $\omega = k c_s = 0.393$ (period $T_{\text{iaw}} = 16$); the
imaginary part is ion Landau damping. At $c_s/v_{thi} = 1.73$ the mode is strongly damped
($\lvert\gamma\rvert/\omega \approx 0.24$), which is why the FLEKS fast deck checks boundedness
rather than fitting the rate — and why the rate is *measurable* here: it decays by three orders
of magnitude in 50 $\Omega_{ci}^{-1}$.

## 3. Running the demo

```julia
using VlasovDG
using KernelAbstractions

# 16 spatial elements, 20x8x8 velocity blocks, T_e = 1, T_i = 1/3, B = 0
sim = setup_iaw_demo(Nx = 16, Nv = (20, 8, 8), Te = 1.0, Ti = 1 / 3)

# 2500 steps of dt = 0.02 give t = 50, i.e. more than three acoustic periods
res = run_demo_iaw(n_steps = 2500, dt = 0.02)
```

or directly:

```bash
julia --project=. examples/demo_iaw.jl
```

The simulation advances a `Simulation` built with `Bx = 0`, `Te = 1`, `P = 3`. Each step evaluates
the moments, the Ohm law above, and the Faraday subcycle; the Zhang–Shu limiter is switched off
because it is a discontinuity device and is not neutral for a smooth Maxwellian (it injects about
30 % kinetic energy on an isotropic equilibrium at this resolution).

## 4. Results

![Ion acoustic wave](../assets/figures/fig_demo_iaw.png)

*Ion acoustic wave in an unmagnetised hybrid plasma. (a) Relative density perturbation
$\delta n/n_0$: the pattern travels at the acoustic speed and fades as the wave damps. (b) L2 norm
of the perturbation on a logarithmic scale, with the fitted rate $\gamma = -0.0905$ and the
FLEKS/Hybrid-VPIC reference $\gamma = -0.0932$. Both lines are anchored at the start of the fit
window so that only the slopes are compared (the two codes normalise the L2 norm differently).*

| Quantity | Value |
| :--- | :--- |
| $kd_i$ | 0.393 |
| $c_s/v_{thi}$ | 1.73 |
| $\omega = kc_s$ | 0.393 |
| fitted $\gamma$ (this run) | $-0.0905$ |
| FLEKS / Hybrid-VPIC $\gamma$ | $-0.0932$ |
| relative difference | 2.9 % |
| grid | $N_x = 16$, $N_v = (20,8,8)$, $P = 3$ |
| cost | ≈ 2 min on one core |

The decay rate agrees with the PIC reference to 3 % while the *mechanism* is completely different
(noise-free Vlasov ions versus macroparticles), which is the point of the comparison.

## 5. What this demo does not show

At $c_s/v_{thi} \gg 1$ the damping becomes weak and moves into the tail of the ion distribution,
where it is no longer resolved by the velocity grid used here. The companion deck
(`test/physics/deck_iaw.jl`) therefore checks the *dispersion* at $T_e/T_i = 12.5$ — the cold-ion
limit $\omega \to kc_s$ and the kinetic frequency upshift — and gates stability, not $\gamma$.
Reproducing a weak Landau rate needs a tail-resolved velocity grid (of order 40 blocks over
$\pm3\,v_{thi}$) and is left to future work; the doc page would rather state the limit than show a
rate that is really numerical dissipation.

## 6. Reproducing

```bash
julia --project=. examples/demo_iaw.jl                    # run and print the fitted rate
julia --project=. test/physics/run_full.jl                # the deck gates at full resolution
julia --project=docs docs/generate_deck_figures.jl        # regenerate this figure
```
