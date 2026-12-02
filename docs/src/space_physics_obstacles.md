# 3D Space Physics & Immersed Obstacles

LingXiaoBoltz.jl provides a full 3D3V (6-dimensional phase space) discontinuous Galerkin framework coupled with SBP-SAT Dedner GLM electrodynamics, magnetic field splitting, immersed obstacles, and open inflow/outflow domain boundaries for global space physics simulations.

---

## Background Magnetic Field Splitting ($\mathbf{B}_0 + \mathbf{B}_1$)

In planetary and space plasma simulations, planetary bodies possess intense intrinsic magnetic fields (e.g., dipole fields, crustal fields) that can be several orders of magnitude stronger than the interplanetary magnetic field (IMF) or induced dynamic fields.

To eliminate numerical errors associated with discretizing curl-free static fields, LingXiaoBoltz.jl splits the total magnetic field:
$$\mathbf{B}(\mathbf{x}, t) = \mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$$

where:
- $\mathbf{B}_0(\mathbf{x})$ is a time-invariant background field satisfying $\nabla \times \mathbf{B}_0 = 0$ (or $\mathbf{J}_0 = 0$) and $\nabla \cdot \mathbf{B}_0 = 0$ analytically.
- $\mathbf{B}_1(\mathbf{x}, t)$ is the dynamic plasma magnetic field evolved numerically via Faraday's Law and Dedner GLM divergence cleaning.

### Induction Equation & Generalized Ohm's Law
The dynamic field evolves via:
$$\frac{\partial \mathbf{B}_1}{\partial t} + \nabla \times \mathbf{E} + \nabla \psi = 0$$

$$\mathbf{E} = -\mathbf{u}_i \times (\mathbf{B}_0 + \mathbf{B}_1) + \frac{1}{q_e n_e} (\mathbf{J}_1 \times (\mathbf{B}_0 + \mathbf{B}_1)) - \frac{1}{q_e n_e} \nabla p_e + \eta \mathbf{J}_1$$

Notice that only the dynamic current $\mathbf{J}_1 = \nabla \times \mathbf{B}_1$ enters the Hall and resistive terms since $\mathbf{J}_0 = \nabla \times \mathbf{B}_0 = 0$.

### Supported Background Fields
- `UniformBackgroundField`: Constant ambient field $\mathbf{B}_0 = (B_{0x}, B_{0y}, B_{0z})$.
- `DipoleField`: Analytical planetary magnetic dipole with regularized core radius:
  $$\mathbf{B}_0(\mathbf{r}) = \frac{3 (\mathbf{m} \cdot \mathbf{r}) \mathbf{r} - r^2 \mathbf{m}}{(r^2 + r_0^2)^{5/2}}$$

```julia
using LingXiaoBoltz

# Create a planetary magnetic dipole centered at the origin
dipole = DipoleField(
    center = (0.0, 0.0, 0.0),
    moment = (0.0, 0.0, 4.0),
    core_radius = 0.5
)
```

---

## Immersed Obstacle Electrodynamics

Planetary bodies (such as planets, moons, asteroids, or spacecraft) are modeled via immersed boundaries with `SphericalObstacle`.

### Particle Boundary Conditions
- `:absorbing`: Plasma particles entering $r \le R_{\text{body}}$ are absorbed (distribution function $f(\mathbf{x}, \mathbf{v}) = 0$).
- `:reflecting`: Particles specularly bounce off the obstacle surface.

### Field Boundary Conditions
- `:insulating`: Ideal-insulator core ($\sigma = 0, \mathbf{J} = 0$). Solves $\nabla^2 \mathbf{E} = 0$ inside the obstacle with Dirichlet values from the exterior plasma $\mathbf{E}$ on the surface (matrix-free GLL spectral-element PCG on the obstacle bounding box), leaving $\mathbf{B}_1$ and $\psi$ un-damped so uniform convective fields pass through with zero spurious surface curl and time-varying external fields propagate into the core via Faraday's law.
- `:dielectric`: Frozen-flux core. Smoothly damps $\mathbf{E} \to 0$ and $\psi \to 0$ inside the obstacle via a $C^1$ mollifier $\chi(r)$ while leaving $\mathbf{B}_1$ un-damped (holds interior $\mathbf{B}_1$ static).
- `:conducting` (or `:superconducting`): Smooth Brinkman volume penalization that damps $\mathbf{E}, \psi \to 0$ and exponentially damps $\mathbf{B}_1$ inside the core (`penalization_rate`).

### Regularized Hall Weighting in Deep Cavities
When ions are absorbed inside an obstacle or in deep lunar wakes, density drops toward zero ($n \to 0$). Standard hybrid models divide by $n$, causing numerical division-by-zero catastrophe.

LingXiaoBoltz.jl regularizes the Hall and electron pressure terms via:
$$w_{\text{hall}} = \frac{n}{n^2 + n_{\text{cutoff}}^2}$$

- When $n \gg n_{\text{cutoff}}$, $w_{\text{hall}} \approx \frac{1}{n}$ (exact physical Hall physics).
- When $n \ll n_{\text{cutoff}}$ (deep wake or solid interior), $w_{\text{hall}} \to 0$, naturally and smoothly shutting down anomalous currents and electric fields without artificial density floors.

```julia
obs = SphericalObstacle(
    center = (0.0, 0.0, 0.0),
    radius = 1.0,
    particle_bc = :absorbing,
    field_bc = :dielectric
)
```

---

## Magnetosphere–Ionosphere (M-I) Coupling

For 3D3V dipole magnetosphere runs, `IonosphereConfig` / `IonosphereCoupler` (backed by [`IonosphereElectrodynamics.jl`](https://github.com/JuliaSpacePhysics/IonosphereElectrodynamics.jl)) replaces the static inner obstacle with a self-consistent thin-shell ionospheric boundary condition:

1. Extracts 3D total-$\mathbf{B}$ field-aligned currents $J_\parallel = (\mathbf{J} \cdot \mathbf{B}_{\mathrm{tot}}) / |\mathbf{B}_{\mathrm{tot}}|$ at $r = r_{\mathrm{fac}} \ge r_{\mathrm{ib}}$ and maps them along dipole field lines down to a 2D spherical thin-shell ionosphere at $r = r_{\mathrm{iono}} \le r_{\mathrm{ib}}$ with flux-tube scaling $(B_0(r_{\mathrm{iono}}) / |\mathbf{B}_{\mathrm{tot}}(r_{\mathrm{fac}})|)(B_{r,I}/B_I)$.
2. Evaluates Pedersen and Hall conductances (`UniformConductance`, `SolarEUVConductance`, `MoenBrekkeEUVConductance`, `AuroralConductance`, `CustomConductance`) using the full dipole dip-angle conductance tensor ($\Sigma_0$, Pedersen, Hall, and Cowling terms).
3. Solves $\nabla_h \cdot (\mathbf{\Sigma} \cdot \nabla_h \Phi) = J_r^{\text{outward}}$ on both hemispheres using ILU(0)-preconditioned BiCGSTAB (`solve_ionosphere!`) and maps $\mathbf{E}_{\mathrm{IB}} = -\nabla\Phi - (\boldsymbol{\Omega}_{\mathrm{corot}} \times \Delta\mathbf{r}) \times \mathbf{B}_0$ back along dipole field lines to the 3D inner boundary ($r < r_{\mathrm{ib}}$) with $\mathbf{E}_{\mathrm{IB}} \cdot \mathbf{B}_0 \equiv 0$.
4. Enforces $\mathbf{E} \to \mathbf{E}_{\mathrm{IB}}$ via a smooth $C^1$ interior mollifier while leaving tangential $\mathbf{B}_1$ free to evolve through Faraday's law, and optionally populates $f$ inside $r < r_{\mathrm{ib}}$ as a discrete-quadrature-normalized drifting Maxwellian at $(n_{\mathrm{ib}}, T_{\mathrm{ib}}, \mathbf{u}_E)$ (`particle_bc = :ionosphere`).

```julia
cfg = IonosphereConfig(
    r_ib = 1.5,
    r_iono = 1.0,
    dipole_moment = (0.0, 0.0, -5.0),
    conductance = SolarEUVConductance(sigma_P_day = 10.0, sigma_H_day = 15.0, sigma_P_night = 1.0, sun_dir = (-1.0, 0.0, 0.0)),
    omega_corot = 0.05,
    particle_bc = :ionosphere,
    n_ib = 1.0,
    T_ib = 0.2
)
coupler = IonosphereCoupler(cfg)
```

A runnable 3D3V demonstration comparing uniform Pedersen/Hall conductances against a dayside `SolarEUVConductance` profile with planetary corotation and coupled `:ionosphere` particles is provided in `examples/demo_ionosphere_coupling.jl`.

![3D3V Magnetosphere–Ionosphere Coupling](assets/figures/fig_ionosphere_coupling.png)

*Figure 5: 3D3V Magnetosphere–Ionosphere coupling demonstration (`examples/demo_ionosphere_coupling.jl`) — (a) northern polar dial map of dipole-mapped outward field-aligned current $J_r^{\text{outward}}$ ($+$upward/red at dusk `-y`, $-$downward/blue at dawn `+y`), (b) northern ionospheric potential $\Phi$ and $\mathbf{E}\times\mathbf{B}_0$ vectors showing the dawn-positive / dusk-negative two-cell antisunward flow pattern rotated by Solar EUV and Hall conductance, (c) conductance sweep confirming exact $\Sigma_P^{-1}$ scaling of CPCP and $\max|\mathbf{E}_{\mathrm{IB}}|$, and (d) coupled 3D3V time evolution of northern CPCP.*

### Global 3D Mini-Magnetosphere Benchmark
When a magnetized solar wind encounters a planetary magnetic dipole, a mini-magnetosphere forms with a compressed dayside magnetopause cavity, bow shock, polar cusps, and an extended nightside magnetotail. Using the memory-reduced 3D3V configuration (`FT = Float32`, `FTF = Float64`, `P = (4, 2)`, `:lowstorage_rk2`, `sparse = true`), the 3D3V benchmark runs on a $12 \times 8 \times 8 \times 4^3$ grid (`6,144` active blocks, $12.5\%$ occupancy) in `~59 MiB` of RAM.

![3D Global Mini-Magnetosphere](assets/figures/fig_mini_magnetosphere_3d.png)

*Figure 3: 3D3V Mini-Magnetosphere benchmark — (a) meridional $(y=0)$ density cut with draped and reconnected magnetic field lines, (b) equatorial $(z=0)$ total magnetic field magnitude $|\mathbf{B}_0 + \mathbf{B}_1|$ and diverted solar-wind streamlines, (c) 1D subsolar stagnation-line profiles $(y=0, z=0)$ showing the bow shock and magnetopause standoff, and (d) meridional $(y=0)$ $|\mathbf{B}_0 + \mathbf{B}_1|$ cut showing dayside dipole compression and polar cusps.*

### 3D Lunar Wake Cavity Benchmark
When solar wind plasma impacts an unmagnetized absorbing body such as the Moon, a deep kinetic wake cavity forms downstream bounded by Mach-cone rarefaction wings and refilled along $\mathbf{B}_{\text{IMF}}$ by ambipolar expansion. The regularized Hall cutoff ensures smooth, uncorrupted field transitions even in low-density cavity voids.

![3D Lunar Wake Cavity](assets/figures/fig_lunar_wake_3d.png)

*Figure 4: 3D3V Lunar Wake Cavity benchmark — (a) equatorial $(z=0)$ density cut showing the wake shadow, Mach-cone rarefaction boundaries, and ambipolar inflow streamlines, (b) equatorial $(z=0)$ normalized magnetic field magnitude $|\mathbf{B}|/B_0$ showing central diamagnetic compression and rarefaction wings, (c) 1D central-axis profiles $(y=0, z=0)$ across the Moon and downstream refilling, and (d) transverse cross-wake density profiles across the cavity flanks at near, mid, and far downstream distances alongside the converging ambipolar inflow $u_y(y)$.*

---

## 3D Open Domain Boundaries

All six faces are independent objects. Each accepts any of the four condition types, so an upstream
inflow face can coexist with open sides and a reflecting inner boundary:

```julia
bcs = DomainBoundaries3D(
    x_min = InflowBoundary(
        n0 = 1.0,
        u0 = (0.8, 0.0, 0.0),
        T0 = 0.2,
        B1_ext = (0.0, 0.0, 0.1)
    ),
    x_max = OutflowBoundary(),
    y_min = OutflowBoundary(),
    y_max = OutflowBoundary(),
    z_min = OutflowBoundary(),
    z_max = OutflowBoundary()
)

apply_domain_boundaries_3d!(sim.fields, sim.pool, sim.basis, sim.grid, bcs)
```

All six keywords default to `PeriodicBoundary()`.

### Condition reference

| Condition | Field treatment | Distribution treatment | Verified |
| :--- | :--- | :--- | :--- |
| `PeriodicBoundary()` | Wraps the opposite face | Wraps the opposite face's ghost plane | `test/test_3d_boundaries.jl` |
| `OutflowBoundary()` | Zero-gradient extrapolation | Copies the interior trace into the ghost plane | `test/test_3d_boundaries.jl` |
| `InflowBoundary(; n0, u0, T0, B1_ext)` | Pins $B_1 = B_{1,\text{ext}}$ and $E_t = -u_0 \times B_1$ | Injects a normalised half-Maxwellian | `test/test_3d_boundaries.jl` |
| `ConductingWallBoundary()` | Zeroes $B_n$ and $E_t$ | Specular reflection of the incoming half with a Lagrange mirror lookup, positivity-clipped | `test/test_conducting_boundaries.jl`, `test/test_3d_boundaries.jl` |

### Face support matrix

| Face | Periodic | Inflow | Outflow | Conducting wall |
| :--- | :---: | :---: | :---: | :---: |
| `x_min` | ✓ | ✓ | ✓ | ✓ |
| `x_max` | ✓ | ✓ | ✓ | ✓ |
| `y_min` | ✓ | ✓ | ✓ | ✓ |
| `y_max` | ✓ | ✓ | ✓ | ✓ |
| `z_min` | ✓ | ✓ | ✓ | ✓ |
| `z_max` | ✓ | ✓ | ✓ | ✓ |

Every cell above is exercised in `test/test_3d_boundaries.jl` (≈110k assertions). The guarantees
that make them usable:

- **Inflow normalisation.** The injected Maxwellian's discrete moments reproduce the prescribed
  $(n, \mathbf u, T)$ to $10^{-12}$ — a mismatch here is invisible in the fields and corrupts the
  run slowly, so it is asserted rather than assumed.
- **Wall shielding.** A conducting wall suppresses the normal $\mathbf B_1$ and the tangential
  $\mathbf E$ by ≥ 99 %, with no checkerboard $B_z$ grid-scale patches (`test/test_conducting_boundaries.jl`).
- **Periodic round trip** is bitwise exact; **outflow** preserves a uniform state to $10^{-14}$.

### Ghost planes and the application order

The 3D phase-space pool carries six ghost planes — `f_bc_x_left`, `f_bc_x_right`, `f_bc_y_left`,
`f_bc_y_right`, `f_bc_z_left`, `f_bc_z_right` — populated by the same exact discrete quadrature
normalisation used in 2D.

Boundaries are applied in a fixed order, and the order is part of the contract:

1. **outer boundary ghosts** (this section),
2. **immersed-obstacle masking** ([§2](#immersed-obstacle-electrodynamics)),
3. **GLM divergence cleaning**.

A node is therefore never masked twice, and a ghost plane written by a boundary is never
overwritten by an obstacle that happens to overlap the face. `test/test_3d_boundaries.jl` asserts the
ghost → obstacle ordering explicitly.

> [!NOTE]
> In a distributed run an inter-rank face is *not* a boundary: it receives the neighbour's interior
> trace through the halo exchange instead. A face is either inter-rank or physical, never both — see
> [Distributed MPI](distributed_mpi.md).

---

## Full 3D3V Phase-Space Discontinuous Galerkin

In 6-dimensional phase space $(x, y, z, v_x, v_y, v_z)$, the distribution function within each element is approximated by 6D tensor-product GLL Lagrange polynomials:
$$f(\mathbf{x}, \mathbf{v}, t) \approx \sum_{p=1}^{N_p} f_p(t) \ell_{i}(x) \ell_{j}(y) \ell_{k}(z) \ell_{m}(v_x) \ell_{n}(v_y) \ell_{q}(v_z)$$

Each 6D element interacts with its neighbors across 12 hyper-faces (6 in configuration space, 6 in velocity space). Upwind numerical fluxes ensure strict stability, conservation, and monotonicity when combined with the Zhang-Shu maximum-principle-satisfying positivity limiter in 3D.

Time integration can be performed with:
- SSP-RK3 Vlasov stages (`ssp_rk3_hybrid_step_3d!`)
- 2-register Low-Storage SSP-RK2 Vlasov stages (`ssp_rk2_lowstorage_hybrid_step_3d!`) for large memory-constrained 3D meshes.

Both are Strang-coupled to the subcycled field solver and second order in `dt`
([Mathematical Formulation](mathematical_formulation.md) §5.1).
