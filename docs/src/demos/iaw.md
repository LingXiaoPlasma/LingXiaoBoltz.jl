# Ion Acoustic Wave in an Unmagnetised Hybrid Plasma

This tutorial runs a **hybrid-kinetic ion acoustic wave (IAW)**: kinetic ions, massless
isothermal electrons, and **no magnetic field**. It is the LingXiaoBoltz counterpart of the FLEKS /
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

Following the FLEKS `iaw` benchmark deck, the initial condition on $x \in [-L/2, L/2]$ ($L = 16\,d_i$) is a pure sinusoidal density perturbation with **zero initial bulk flow**,

$$n(x, 0) = n_0\left[1 + \epsilon\sin(kx)\right], \qquad
u_x(x, 0) = 0, \qquad f(\mathbf x, \mathbf v, 0) = n(x, 0)\,g(\mathbf v),$$

with $\epsilon = 0.02$, $kd_i = 2\pi/16 \approx 0.3927$, $T_e = 1$, $T_i = 1/3$ in hybrid units
($v_A = \Omega_{ci} = d_i = m_i = 1$). The isothermal electron closure gives the cold-ion sound speed

$$c_s = \sqrt{T_e/m_i} = 1, \qquad \frac{c_s}{v_{thi}} = \frac{1}{\sqrt{T_i}} = \sqrt{3} \approx 1.732,$$

matching the FLEKS / Hybrid-VPIC temperature ratio ($T_e / T_i = 3$).

Because $u_x(x, 0) = 0$, the initial density perturbation decomposes equally into $+k$ and $-k$
counter-propagating ion-acoustic waves, producing a **damped standing wave**:

$$\frac{\delta n(x, t)}{n_0} \propto \epsilon\sin(kx)\cos(\omega_r t + \phi)\,e^{\gamma t}.$$

Its $L_2$ norm $\|\delta n/n_0\|_2(t)$ oscillates as rectified half-period arches $|\cos(\omega_r t + \phi)|\,e^{\gamma t}$ whose peaks trace the exponential Landau-damping envelope $e^{\gamma t}$ and whose peak-to-peak spacing $\Delta t_{\text{peak}} = \pi/\omega_r$ directly measures the kinetic oscillation frequency $\omega_r$.

## 2. Dispersion relation

With massless isothermal electrons the quasi-neutral kinetic-ion dispersion relation is

$$1 + \frac{T_e}{T_i}\Big[1 + \zeta Z(\zeta)\Big] = 0, \qquad
\zeta = \frac{\omega}{\sqrt{2}\,k v_{thi}}, \qquad v_{thi} = \sqrt{T_i},$$

where $Z(\zeta)$ is the plasma dispersion function. While the cold-ion ($T_i \to 0$) fluid limit gives $\omega = k c_s \approx 0.3927$, finite ion thermal pressure ($T_e / T_i = 3$) shifts the phase velocity upward ($\omega_r / k \approx 1.520\,c_s$). Solving the exact kinetic dispersion relation yields the least-damped ion-acoustic root:

$$\omega_r = 0.5968\,\Omega_{ci} \quad \left(T_{\text{iaw}} = \frac{2\pi}{\omega_r} \approx 10.53\,\Omega_{ci}^{-1}\right), \qquad \gamma = -0.0932\,\Omega_{ci}.$$

At $c_s/v_{thi} \approx 1.732$ the mode is strongly damped ($\lvert\gamma\rvert/\omega_r \approx 0.156$), decaying by two orders of magnitude over $50\,\Omega_{ci}^{-1}$ ($\sim 4.75$ wave periods). In hybrid-PIC simulations (`FLEKS`), macroparticle shot noise floors the $L_2$ norm after $t \approx 22\,\Omega_{ci}^{-1}$; in `LingXiaoBoltz.jl`, the Eulerian DG representation follows the standing-wave envelope cleanly through all nine half-periods to $t = 50\,\Omega_{ci}^{-1}$.

## 3. Running the demo

```julia
using LingXiaoBoltz
using KernelAbstractions

# 16 spatial elements, 32x4x4 velocity blocks (P = 4), T_e = 1, T_i = 1/3, B = 0
sim = setup_iaw_demo(Nx = 16, Nv = (32, 4, 4), P = 4, Te = 1.0, Ti = 1 / 3)

# 2500 steps of dt = 0.02 give t = 50 (~4.75 acoustic periods)
res = run_demo_iaw(n_steps = 2500, dt = 0.02)
```

or directly:

```bash
julia --project=. examples/demo_iaw.jl
```

The simulation advances a `Simulation` built with `Bx = 0`, `Te = 1`, `P = 4`. Because $\mathbf B = 0$ and the wave varies only along $x$, $(v_y, v_z)$ are spectator coordinates and resolution is concentrated along the active resonant direction $v_x$ (`Nv = (32, 4, 4)`). Each step evaluates the moments and the electron-pressure Ohm law above; the Zhang–Shu limiter is switched off because it is a shock/discontinuity device and is not neutral for a smooth Maxwellian.

## 4. Results

![Ion acoustic wave](../assets/figures/fig_demo_iaw.png)

*Ion acoustic wave in an unmagnetised hybrid plasma. (a) Relative density perturbation
$\delta n/n_0(x, t)$: the standing wave flips phase every half-period $\pi/\omega_r \approx 5.26\,\Omega_{ci}^{-1}$ while fading via ion Landau damping. (b) Relative density perturbation $L_2$ norm $\|\delta n/n_0\|_2$ on a logarithmic scale, showing the standing-wave envelope peaks ($\omega_r \approx 0.594\,\Omega_{ci}$), the fitted exponential envelope ($\gamma = -0.0939\,\Omega_{ci}$), and the analytical / FLEKS / Hybrid-VPIC reference ($\gamma = -0.0932\,\Omega_{ci}$).*

| Quantity | Value |
| :--- | :--- |
| $kd_i$ | 0.3927 ($2\pi/16$) |
| $c_s/v_{thi}$ | 1.732 ($\sqrt{3}$) |
| analytical $\omega_r$ / measured $\omega_r$ | $0.5968$ / $0.594\,\Omega_{ci}$ (FLEKS: $0.5945$) |
| fitted $\gamma$ (standing-wave envelope) | $-0.0939\,\Omega_{ci}$ |
| analytical / FLEKS / Hybrid-VPIC $\gamma$ | $-0.0932\,\Omega_{ci}$ |
| relative difference in $\gamma$ | 0.75 % |
| grid | $N_x = 16$, $N_v = (32,4,4)$, $P = 4$ |
| cost | ≈ 32 s (multithreaded CPU) |

Both the oscillation frequency $\omega_r$ and the Landau damping rate $\gamma$ agree with exact kinetic theory and the FLEKS hybrid-PIC benchmark to better than 1 %, while tracking the standing wave more than an order of magnitude below the PIC particle-noise floor.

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
