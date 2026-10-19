---
---

# 3D Space Physics & Immersed Obstacles {#3D-Space-Physics-and-Immersed-Obstacles}

VlasovDG.jl provides a full 3D3V (6-dimensional phase space) discontinuous Galerkin framework coupled with SBP-SAT Dedner GLM electrodynamics, magnetic field splitting, immersed obstacles, and open inflow/outflow domain boundaries for global space physics simulations.


---


## Background Magnetic Field Splitting ($\mathbf{B}_0 + \mathbf{B}_1$) {#Background-Magnetic-Field-Splitting-\mathbf{B}_0-\mathbf{B}_1}

In planetary and space plasma simulations, planetary bodies possess intense intrinsic magnetic fields (e.g., dipole fields, crustal fields) that can be several orders of magnitude stronger than the interplanetary magnetic field (IMF) or induced dynamic fields.

To eliminate numerical errors associated with discretizing curl-free static fields, VlasovDG.jl splits the total magnetic field: $\mathbf{B}(\mathbf{x}, t) = \mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$

where:
- 
    $$\mathbf{B}_0(\mathbf{x})$$
    is a time-invariant background field satisfying $\nabla \times \mathbf{B}_0 = 0$ (or $\mathbf{J}_0 = 0$) and $\nabla \cdot \mathbf{B}_0 = 0$ analytically.
    
- 
    $$\mathbf{B}_1(\mathbf{x}, t)$$
    is the dynamic plasma magnetic field evolved numerically via Faraday's Law and Dedner GLM divergence cleaning.
    

### Induction Equation & Generalized Ohm's Law {#Induction-Equation-and-Generalized-Ohm's-Law}

The dynamic field evolves via: $\frac{\partial \mathbf{B}_1}{\partial t} + \nabla \times \mathbf{E} + \nabla \psi = 0$

$$\mathbf{E} = -\mathbf{u}_i \times (\mathbf{B}_0 + \mathbf{B}_1) + \frac{1}{q_e n_e} (\mathbf{J}_1 \times (\mathbf{B}_0 + \mathbf{B}_1)) - \frac{1}{q_e n_e} \nabla p_e + \eta \mathbf{J}_1$$

Notice that only the dynamic current $\mathbf{J}_1 = \nabla \times \mathbf{B}_1$ enters the Hall and resistive terms since $\mathbf{J}_0 = \nabla \times \mathbf{B}_0 = 0$.

### Supported Background Fields {#Supported-Background-Fields}
- `UniformBackgroundField`: Constant ambient field $\mathbf{B}_0 = (B_{0x}, B_{0y}, B_{0z})$.
    
- `DipoleField`: Analytical planetary magnetic dipole with regularized core radius: $\mathbf{B}_0(\mathbf{r}) = \frac{3 (\mathbf{m} \cdot \mathbf{r}) \mathbf{r} - r^2 \mathbf{m}}{(r^2 + r_0^2)^{5/2}}$
    

```julia
using VlasovDG

# Create a planetary magnetic dipole centered at the origin
dipole = DipoleField(
    center = (0.0, 0.0, 0.0),
    moment = (0.0, 0.0, 4.0),
    core_radius = 0.5
)
```



---


## Immersed Obstacle Electrodynamics {#Immersed-Obstacle-Electrodynamics}

Planetary bodies (such as planets, moons, asteroids, or spacecraft) are modeled via immersed boundaries with `SphericalObstacle`.

### Particle Boundary Conditions {#Particle-Boundary-Conditions}
- `:absorbing`: Plasma particles entering $r \le R_{\text{body}}$ are absorbed (distribution function $f(\mathbf{x}, \mathbf{v}) = 0$).
    
- `:reflecting`: Particles specularly bounce off the obstacle surface.
    

### Field Boundary Conditions {#Field-Boundary-Conditions}
- `:dielectric`: Interior electric field is zeroed out ($\mathbf{E} = 0$), allowing magnetic flux to permeate or hold static.
    
- `:conducting`: Perfect electric conductor with $\mathbf{E}_{\parallel} = 0$ on the surface and $\mathbf{E} = 0$ inside.
    

### Regularized Hall Weighting in Deep Cavities {#Regularized-Hall-Weighting-in-Deep-Cavities}

When ions are absorbed inside an obstacle or in deep lunar wakes, density drops toward zero ($n \to 0$). Standard hybrid models divide by $n$, causing numerical division-by-zero catastrophe.

VlasovDG.jl regularizes the Hall and electron pressure terms via: $w_{\text{hall}} = \frac{n}{n^2 + n_{\text{cutoff}}^2}$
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


### Global 3D Mini-Magnetosphere Benchmark {#Global-3D-Mini-Magnetosphere-Benchmark}

When a magnetized solar wind encounters a planetary magnetic dipole, a mini-magnetosphere forms with a compressed dayside magnetopause cavity and an extended nightside magnetotail.


![](assets/figures/fig_mini_magnetosphere_3d.png)


_Figure 3: 3D Mini-Magnetosphere benchmark showing midplane $(z=0)$ plasma density compression and obstacle dipole cavity (left), 1D density profile along the Sun-obstacle stagnation line showing the bow compression and magnetopause standoff (top right), and total magnetic field magnitude $|B_0 + B_1|$ showing dayside dipole field compression (bottom right)._

### 3D Lunar Wake Cavity Benchmark {#3D-Lunar-Wake-Cavity-Benchmark}

When solar wind plasma impacts an unmagnetized absorbing body such as the Moon, a deep kinetic wake cavity forms downstream. The regularized Hall cutoff ensures smooth, uncorrupted field transitions even in extreme low-density cavity voids ($n \ll 10^{-2}$).


![](assets/figures/fig_lunar_wake_3d.png)


_Figure 4: 3D Lunar Wake Cavity benchmark showing midplane $(z=0)$ plasma density depletion downstream of an absorbing spherical obstacle (left), 1D wake density profile along the central axis $(y=0, z=0)$ demonstrating smooth cavity refilling (top right), and cross-wake density profile across the cavity flanks $(x = 1.5, z=0)$ (bottom right)._


---


## 3D Open Domain Boundaries {#3D-Open-Domain-Boundaries}

For global space simulations, boundaries support inflow of upstream solar wind and free outflow of plasma:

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
```



---


## Full 3D3V Phase-Space Discontinuous Galerkin {#Full-3D3V-Phase-Space-Discontinuous-Galerkin}

In 6-dimensional phase space $(x, y, z, v_x, v_y, v_z)$, the distribution function within each element is approximated by 6D tensor-product GLL Lagrange polynomials: $f(\mathbf{x}, \mathbf{v}, t) \approx \sum_{p=1}^{N_p} f_p(t) \ell_{i}(x) \ell_{j}(y) \ell_{k}(z) \ell_{m}(v_x) \ell_{n}(v_y) \ell_{q}(v_z)$

Each 6D element interacts with its neighbors across 12 hyper-faces (6 in configuration space, 6 in velocity space). Upwind numerical fluxes ensure strict stability, conservation, and monotonicity when combined with the Zhang-Shu maximum-principle-satisfying positivity limiter in 3D.

Time integration can be performed with:
- 3-stage SSP-RK3 (`ssp_rk3_hybrid_step_3d!`)
    
- 2-register Low-Storage SSP-RK2 (`ssp_rk2_lowstorage_hybrid_step_3d!`) for large memory-constrained 3D meshes.
    
