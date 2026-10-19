---
---

# Physical Validations & Verification Benchmarks {#Physical-Validations-and-Verification-Benchmarks}

`VlasovDG.jl` has been verified against canonical physical benchmarks, laboratory plasma physics problems, and analytical kinetic dispersion theory.
> 
> [!NOTE] For computational performance profiling, memory footprint benchmarks, and automated continuous performance tracking with `AirspeedVelocity.jl`, see the [Computational Performance & Scaling](performance.md) page.
> 



---


## 1. GEM Magnetic Reconnection Challenge {#1.-GEM-Magnetic-Reconnection-Challenge}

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


### Equilibrium Setup (Harris Sheet) {#Equilibrium-Setup-Harris-Sheet}
- **Magnetic Field:** $\mathbf{B}_0(y) = B_0 \tanh\left(\frac{y}{\lambda}\right) \hat{\mathbf{x}} + B_g \hat{\mathbf{z}}$ with half-width $\lambda = 0.5\,d_i$, $B_0 = 1.0$, and optional guide field $B_g$.
    
- **Plasma Density:** $n_0(y) = n_c \operatorname{sech}^2\left(\frac{y}{\lambda}\right) + n_b$ with core density $n_c = 1.0$ and background density $n_b = 0.2$.
    
- **Trigger Perturbation:** $\psi(x, y) = \psi_0 \cos\left(\frac{2\pi x}{L_x}\right) \cos\left(\frac{\pi y}{L_y}\right), \qquad \mathbf{B}_{\text{pert}} = \nabla \times (\psi \hat{\mathbf{z}})$
    

### Physical Observables Verified {#Physical-Observables-Verified}
1. **Hall Magnetic Quadrupole ($B_z$):** In the ion diffusion region ($d_i$), ions decouple from magnetic field lines while electrons remain magnetized, driving in-plane Hall currents $J_x, J_y$ that induce an out-of-plane quadrupolar $B_z$ field.
    
2. **Normalized Reconnection Rate:** $E_R = \frac{1}{v_A B_0} \left| \frac{\partial \psi(X, t)}{\partial t} \right| \approx 0.1$ matching the standard kinetic benchmark (Birn et al., 2001).
    
3. **Ion VDF Non-Gyrotropy:** Distribution functions extracted at the X-line and separatrices display counter-streaming ion beams and characteristic non-gyrotropic crescent structures.
    

### Live Simulation Visualization {#Live-Simulation-Visualization}

The live benchmark simulation generates macroscopic rectilinear fields and ion distribution functions that are ingested directly with `ReadVTK.jl` and rendered with `CairoMakie.jl`:


![](assets/figures/fig_gem_reconnection.png)


_Figure 1: High-resolution diagnostic fields of 2D GEM Reconnection showing (a) magnetic topology with closed flux contours overlaid on ion density $n/n_0$, and (b) out-of-plane quadrupolar Hall magnetic field $B_z/B_0$ generated in the ion diffusion region._


---


## 2. 2D Collisionless Bow Shock Rippling {#2.-2D-Collisionless-Bow-Shock-Rippling}

Super-Alfvénic solar wind impacting a planetary obstacle forms a collisionless bow shock, converting flow kinetic energy into thermal and magnetic energy via collective electromagnetic fields.

### Setup {#Setup}
- Inflow Mach number $M_A = 3.5$ along $-x$.
    
- Oblique upstream magnetic field $\mathbf{B} = (0.5, 0.0, 0.866)\,B_0$.
    
- Transverse density perturbations along $y$ to seed non-planar shock rippling.
    

### Physical Observables Verified {#Physical-Observables-Verified-2}
1. **Ion Reflection:** A fraction of incoming ions are reflected by the cross-shock electrostatic potential $\Delta \Phi \approx \frac{1}{2} m_i (v_{\text{upstream}}^2 - v_{\text{downstream}}^2)$.
    
2. **Gyro-Phase Bunched Crescents:** Reflected ions gyrate in the upstream magnetic field, forming ring and crescent distributions in $(v_x, v_y, v_z)$.
    
3. **Shock Front Ripples:** Transverse ripples with wavelength $\lambda_y \sim d_i$ propagate along the shock front, driven by kinetic ion-ion cross-field instabilities.
    

### Live Simulation Visualization {#Live-Simulation-Visualization-2}

The shock compression and ion phase space dynamics rendered directly by the `CairoMakie.jl` pipeline:


![](assets/figures/fig_bow_shock_2d.png)


_Figure 2: 2D Collisionless Bow Shock Rippling showing ion density compression $n/n_0$ across the shock front (top left), transverse magnetic field compression $B_y/B_0$ (top right), 1D shock density profile across the ramp (bottom left), and upstream gyrating reflected ion beam in velocity space $(v_x, v_y)$ (bottom right)._


---


## 3. Kinetic Dispersion Parity with PlasmaBO.jl {#3.-Kinetic-Dispersion-Parity-with-PlasmaBO.jl}

`VlasovDG.jl` is tested against the linear kinetic dispersion solver [PlasmaBO.jl](https://github.com/plasma-physics/PlasmaBO.jl):
- **Ion Cyclotron & Fast Magnetosonic Modes:** Small-amplitude magnetic and density perturbations are initialized across wavenumber $k_\parallel d_i \in [0.1, 1.5]$.
    
- **Results:** Simulated wave oscillation frequencies and kinetic Landau/cyclotron damping rates match the exact kinetic dielectric roots from PlasmaBO to **$< 3\%$ error**, validating the SBP-DG spatial and velocity discretizations.
    


---


## 4. 3D Global Obstacle & Wake Interactions {#4.-3D-Global-Obstacle-and-Wake-Interactions}

Global 3D interactions test the fully coupled 3D3V Vlasov-Maxwell system against planetary and lunar magnetosphere observations:
- **Mini-Magnetosphere:** Formation of 3D magnetopause boundaries, magnetic cusp funnels, and diamagnetic cavity shielding.
    
- **Lunar Wake Refilling:** Expansive plasma depletion wake behind non-magnetic obstacles with ambipolar electric field refilling along the wake axis.
    


![](assets/figures/fig_mini_magnetosphere_3d.png)


_Figure 3: 3D Mini-Magnetosphere interaction showing the equatorial density compression and magnetic field lines around a dipolar obstacle._
