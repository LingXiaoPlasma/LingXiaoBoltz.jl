# Physical Validations & Verification Benchmarks

`LingXiaoDG.jl` has been verified against canonical physical benchmarks, laboratory plasma physics problems, and analytical kinetic dispersion theory.

> [!NOTE]
> For computational performance profiling, memory footprint benchmarks, and automated continuous performance tracking with `AirspeedVelocity.jl`, see the [Computational Performance & Scaling](performance.md) page.

---

## 1. GEM Magnetic Reconnection Challenge

Magnetic reconnection is a multi-scale kinetic process where magnetic topology reorganizes, converting stored magnetic energy into plasma kinetic and thermal energy.

```text
               ↑ y
               |     B = +B0 x̂  (Upstream Inflow)
               |---------------------------------
               |        J_z Current Sheet
      ---------+------------- X-point -------------> x
               |        J_z Current Sheet
               |---------------------------------
               |     B = -B0 x̂  (Upstream Inflow)
```

### Equilibrium Setup (Harris Sheet)
- **Magnetic Field:**
  $$\mathbf{B}_0(y) = B_0 \tanh\left(\frac{y}{\lambda}\right) \hat{\mathbf{x}} + B_g \hat{\mathbf{z}}$$
  with half-width $\lambda = 0.5\,d_i$, $B_0 = 1.0$, and optional guide field $B_g$.
- **Plasma Density:**
  $$n_0(y) = n_c \operatorname{sech}^2\left(\frac{y}{\lambda}\right) + n_b$$
  with core density $n_c = 1.0$ and background density $n_b = 0.2$.
- **Trigger Perturbation:**
  $$\psi(x, y) = \psi_0 \cos\left(\frac{2\pi x}{L_x}\right) \cos\left(\frac{\pi y}{L_y}\right), \qquad \mathbf{B}_{\text{pert}} = \nabla \times (\psi \hat{\mathbf{z}})$$

### Physical Observables Verified
1. **Hall Magnetic Quadrupole ($B_z$):**
   In the ion diffusion region ($d_i$), ions decouple from magnetic field lines while electrons remain magnetized, driving in-plane Hall currents $J_x, J_y$ that induce an out-of-plane quadrupolar $B_z$ field.
2. **Normalized Reconnection Rate:**
   $$E_R = \frac{1}{v_A B_0} \left| \frac{\partial \psi(X, t)}{\partial t} \right| \approx 0.1$$
   matching the standard kinetic benchmark (Birn et al., 2001).
3. **Ion VDF Non-Gyrotropy:**
   Distribution functions extracted at the X-line and separatrices display counter-streaming ion beams and characteristic non-gyrotropic crescent structures.

### Live Simulation Visualization
The live benchmark simulation generates macroscopic rectilinear fields and ion distribution functions that are ingested directly with `ReadVTK.jl` and rendered with `CairoMakie.jl`:

![GEM Magnetic Reconnection Simulation](assets/figures/fig_gem_reconnection.png)

*Figure 1: High-resolution diagnostic fields of 2D GEM Reconnection showing (a) magnetic topology with closed flux contours overlaid on ion density $n/n_0$, and (b) out-of-plane quadrupolar Hall magnetic field $B_z/B_0$ generated in the ion diffusion region.*

---

## 2. 2D Collisionless Bow Shock Rippling

Super-Alfvénic solar wind impacting a planetary obstacle forms a collisionless bow shock, converting flow kinetic energy into thermal and magnetic energy via collective electromagnetic fields.

### Setup
- Inflow Mach number $M_A = 3.5$ along $-x$.
- Oblique upstream magnetic field $\mathbf{B} = (0.5, 0.0, 0.866)\,B_0$.
- Transverse density perturbations along $y$ to seed non-planar shock rippling.

### Physical Observables Verified
1. **Ion Reflection:**
   A fraction of incoming ions are reflected by the cross-shock electrostatic potential $\Delta \Phi \approx \frac{1}{2} m_i (v_{\text{upstream}}^2 - v_{\text{downstream}}^2)$.
2. **Gyro-Phase Bunched Crescents:**
   Reflected ions gyrate in the upstream magnetic field, forming ring and crescent distributions in $(v_x, v_y, v_z)$.
3. **Shock Front Ripples:**
   Transverse ripples with wavelength $\lambda_y \sim d_i$ propagate along the shock front, driven by kinetic ion-ion cross-field instabilities.

### Live Simulation Visualization
The shock compression and ion phase space dynamics rendered directly by the `CairoMakie.jl` pipeline:

![2D Collisionless Bow Shock Rippling Simulation](assets/figures/fig_bow_shock_2d.png)

*Figure 2: 2D Collisionless Bow Shock Rippling showing ion density compression $n/n_0$ across the shock front (top left), transverse magnetic field compression $B_y/B_0$ (top right), 1D shock density profile across the ramp (bottom left), and upstream gyrating reflected ion beam in velocity space $(v_x, v_y)$ (bottom right).*

---

## 3. Kinetic Dispersion Parity with PlasmaBO.jl

`LingXiaoDG.jl` is tested against the linear kinetic dispersion solver [PlasmaBO.jl](https://github.com/plasma-physics/PlasmaBO.jl):

- **Ion Cyclotron & Fast Magnetosonic Modes:**
  Small-amplitude magnetic and density perturbations are initialized across wavenumber $k_\parallel d_i \in [0.1, 1.5]$.
- **Results:**
  Simulated wave oscillation frequencies and kinetic Landau/cyclotron damping rates match the exact kinetic dielectric roots from PlasmaBO to **$< 3\%$ error**, validating the SBP-DG spatial and velocity discretizations.

---

## 4. 3D Global Obstacle & Wake Interactions

Global 3D interactions test the fully coupled 3D3V Vlasov-Maxwell system against planetary and lunar magnetosphere observations:

- **Mini-Magnetosphere:** Formation of 3D magnetopause boundaries, magnetic cusp funnels, and diamagnetic cavity shielding.
- **Lunar Wake Refilling:** Expansive plasma depletion wake behind non-magnetic obstacles with ambipolar electric field refilling along the wake axis.

![3D Mini-Magnetosphere](assets/figures/fig_mini_magnetosphere_3d.png)

*Figure 3: 3D Mini-Magnetosphere interaction showing the equatorial density compression and magnetic field lines around a dipolar obstacle.*

---

## 5. Phases 11–12 quantitative gates

The benchmarks above are qualitative in the sense that they show *the right physics*. The gates below
are the quantitative checks added when the degree parameterisation, the collision operators and the
distributed layer landed. Each one measures a number against an analytic value or a conservation law,
and each is re-measured on every CI run.

| Gate | Criterion | Measured | Source |
| :--- | :--- | :--- | :--- |
| CGL mirror force | $\mathbf b\cdot(\nabla\cdot\mathbf P_e)$ matches the analytic identity to ≤ 2 % | 0.67 % at $N = 16$, 0.084 % at $N = 32$ | `test/test_electron_closure.jl` |
| CGL energy closure | partition closes to $10^{-12}$ over 500 steps | within tolerance | `test/test_electron_closure.jl` |
| Coulomb conservation | mass per species, total momentum, total energy drift ≤ $10^{-13}$ | at round-off | `test/test_coulomb_collisions.jl` |
| Coulomb equipartition | pair rate within 5 % of the analytic quadrature | 4.4 % | `test/test_coulomb_collisions.jl` |
| $H$-theorem | total kinetic entropy non-decreasing over 200 steps | monotone | `test/test_coulomb_collisions.jl` |
| 3D wall shielding | normal $B_1$ and tangential $E$ suppressed by ≥ 99 % | ≥ 99 %, no checkerboard $B_z$ | `test/test_3d_boundaries.jl` |
| 3D inflow moments | injected Maxwellian reproduces $(n,\mathbf u,T)$ to $10^{-12}$ | within tolerance | `test/test_3d_boundaries.jl` |
| Two-velocity separation | mass- vs charge-weighted velocity for H⁺/O⁺ differ by ≥ 2× | ≈ 7.9× in the demo, 8.5× analytically | `test/test_multispecies_3d.jl` |
| 2/4-rank agreement | distributed solution matches serial to $10^{-12}$ | within tolerance | `test/test_mpi_ghost.jl` |
| Cross-rank conservation | mass drift ≤ $10^{-13}$ over 100 steps with the limiter active | within tolerance | `test/test_mpi_ghost.jl` |
| Degree independence | $P = 4$ results bitwise unchanged across the parameterisation | identical fingerprints | `test/reference_fingerprints.jl` |

The full reproduction table, including the performance numbers, is in
[Numerical Verification](numerical_verification.md) §8.

---

## 6. Phase 16 hybrid physics decks

Phases 1–15 verified the *numerics* (order, conservation, fingerprints) and the *global* physics
(reconnection, shocks, magnetospheres). Phase 16 adds decks that measure **one term of the
generalized Ohm's law at a time** against linear theory, in the spirit of the FLEKS hybrid-PIC
regression suite:

| Deck | What it isolates | Reference | Measured | Source |
| :--- | :--- | :--- | :--- | :--- |
| [`iaw`](demos/iaw.md) | Electron pressure gradient (bipolar field) with $\mathbf B = 0$, kinetic-ion Landau damping | FLEKS/Hybrid-VPIC $\gamma = -0.0932$, $\omega_r = 0.5968$ | $\gamma = -0.0939$ (0.75 %), $\omega_r = 0.594$ | `examples/demo_iaw.jl` |
| `iaw` dispersion | Same term, weak-damping regime | $\omega \to kc_s$, kinetic upshift | $\omega/(kc_s) = 1.020 \to 1.13$ | `test/physics/deck_iaw.jl` |
| [`pcai`](demos/pcai.md) | Anisotropic ion kinetics + Hall term at $kd_i = 0.6$ | PlasmaBO/FLEKS $\gamma/\Omega_{ci} = 0.1621$, $\omega/\Omega_{ci} = 0.5805$ | $\gamma = 0.1547$, $\omega = 0.5736$ (CI); $\gamma = 0.1619$, $\omega = 0.5796$ at $P=4$ | `test/physics/deck_pcai.jl` |
| `pcai` control | No instability without anisotropy | growth $\le 3\times$ | $0.28\times$ | `test/physics/deck_pcai.jl` |
| `pcai` field/equilibrium | Ohm–Faraday branch and uniform anisotropic equilibrium | $\omega=-k^2$; $T_\perp/T_\parallel$ stays 3 | within 1 % and 0.2 % energy | `test/test_physics.jl` |
| `whistler` | Right-hand Hall dispersion $(J \times B)/n$ across $kd_i \in \{0.3, 0.45\}$ | Exact Hall-MHD root $\omega/\Omega_{ci} = \{0.3484, 0.5625\}$ | $\{0.3454, 0.5613\}$ ($<1\%$) | `test/physics/deck_whistler.jl` |
| `whistler` inertial | Electron inertia $(m_e/n)\partial_t\mathbf J$ frequency down-shift ($m_e=0.5$) | Exact root $\omega/\Omega_{ci} = 0.4772$ | $0.4745$ ($0.57\%$) | `test/physics/deck_whistler.jl` |
| `iaw` adiabatic | Adiabatic closure $P_e = T_e n^{\gamma_e}$ ($\gamma_e = 5/3$) sound-speed upshift | $\omega_{\text{ad}}/\omega_{\text{iso}} = \sqrt{5/3} = 1.2910$ | $1.2581$ ($2.5\%$) | `test/physics/deck_iaw.jl` |
| `resistive` | Magnetic diffusion $\partial_t\mathbf B = \eta\nabla^2\mathbf B$ | $\gamma = -\eta k^2 = -0.01974$, $\omega = 0$ | $\gamma = -0.01970$ ($0.2\%$) | `test/physics/deck_resistive.jl` |
| `bipolar` / `zerocurrent` | Ambipolar field $E_x = -(T_e/n)\partial_x n$ and quiescent neutral control | Analytic profile; $\|\mathbf B,\mathbf E,\mathbf u\|_\infty \le 10^{-11}$ | $1.6\%$ $L^2$ error; $<10^{-12}$ | `test/physics/deck_resistive.jl` |
| `farley_buneman` (1D sub/super) | Collisional E-region Farley–Buneman instability (`:quasineutral` + BGK + Pedersen/Hall electron drag; $V_d/c_s = 1.05, 2.0$) | Kinetic dispersion root ($\gamma = -0.1299, +0.5972$; $\omega = 6.0912, 11.4959$) vs fluid growth ($+0.7096$) | $\gamma = -0.1294, +0.5953$; $\omega = 6.0899, 11.4986$ ($<0.4\%$); kinetic stabilization observed | `test/test_farley_buneman.jl` |
| `farley_buneman` (2D flow-angle cone) | 2D $\mathbf E\times\mathbf B$ propagation cone ($\mathbf k \parallel \mathbf u_e$ unstable vs $\mathbf k \perp \mathbf u_e$ damped) | Unstable parallel ($\gamma > 0$), damped perpendicular ($\gamma < 0$) | $\gamma_\parallel = +0.5947$, $\gamma_\perp = -0.4112$ | `test/test_farley_buneman.jl` |
| harness | SI↔hybrid unit translation used by every deck | FLEKS $\gamma/\Omega_{ci} = 0.162$ | $0.1621$ | `test/physics/reference.jl` |

Two things the decks established that the qualitative demos could not:

- the Zhang–Shu limiter is **not neutral for a smooth Maxwellian** (+31 % kinetic energy on an
  isotropic $\beta_\parallel = 1$ equilibrium at $P = 3$, +4.5 % with it off), so the linear decks
  run with `apply_limiter = false`;
- ion Landau damping at $c_s/v_{thi} \gg 1$ is **below the velocity-resolution floor** of the CI
  budget; the `iaw` deck therefore gates the dispersion relation and stability rather than a
  rate that would mostly be numerical dissipation.
