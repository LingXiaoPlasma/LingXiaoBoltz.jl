# GEM Magnetic Reconnection Challenge

Magnetic reconnection is a fundamental plasma process where magnetic topology reorganizes, converting stored magnetic energy into plasma kinetic and thermal energy. In kinetic-ion / fluid-electron hybrid models, ion decoupling in the diffusion region generates characteristic Hall magnetic quadrupoles ($B_z$) and fast reconnection rates ($E_R \approx 0.1$).

---

## Physical Problem Setup

The canonical Geospace Environmental Modeling (GEM) challenge (Birn et al., 2001) models reconnection in a 2D Harris current sheet:

- **Magnetic Field:**
  $$\mathbf{B}_0(y) = B_0 \tanh\left(\frac{y}{\lambda}\right) \hat{\mathbf{x}}$$
  with half-width $\lambda = 0.5\,d_i$ and asymptotic field $B_0 = 1.0$.
- **Plasma Density & Kinetic Ion Equilibrium:**
  $$n_0(y) = n_c \operatorname{sech}^2\left(\frac{y}{\lambda}\right) + n_b$$
  with sheet core density $n_c = 1.0$, background density $n_b = 0.2$, $T_i / T_e = 5$ ($T_i = 5/12$, $T_e = 1/12$), and exact two-component Harris + stationary background ion VDF carrying $u_{zi,h} = -2 T_i / (B_0 \lambda)$.
- **Magnetic Perturbation:**
  $$\psi(x, y) = \psi_0 \cos\left(\frac{2\pi x}{L_x}\right) \cos\left(\frac{\pi y}{L_y}\right), \qquad \mathbf{B}_{\text{pert}} = \nabla \times (\psi \hat{\mathbf{z}})$$
  where $\psi_0 = 0.1\,B_0 d_i$, placing an X-point at $(0, 0)$ and O-points at $(\pm L_x/2, 0)$.
- **Boundary Conditions:** Periodic in $x$ (`PeriodicBoundary`), conducting walls with specular ion reflection in $y$ (`ConductingWallBoundary`).
- **Analytical 2D Reconnection Rate:**
  Since $\mathbf{B}_\perp = \nabla \times (\psi \hat{\mathbf{z}})$ and $\partial_t \psi = -E_z$ in 2D, the reconnected flux between the X-point and O-point is
  $$\Delta\psi(t) = \psi(X, t) - \psi(O, t) = \frac{1}{2}\int_{-L_x/2}^{L_x/2} |B_y(x, 0, t)|\,dx$$
  and the normalized reconnection rate satisfies the exact 2D Faraday identity
  $$E_R(t) = \frac{1}{B_0 v_A}\frac{d\Delta\psi}{dt} = -\frac{E_z(X, t) - E_z(O, t)}{B_0 v_A}.$$

---

## Runnable Julia Code

```julia
using LingXiaoBoltz

# Create 2D3V hybrid simulation (periodic in x, conducting walls in y)
sim = Simulation(
    CPU();
    dim = 2,
    P = 3,
    Nx = 16, Ny = 24,
    x_bounds = (-12.8, 12.8),
    y_bounds = (-6.4, 6.4),
    Nv = (4, 4, 4),
    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
    periodic_x = true,
    periodic_y = false,
    Te = 1.0 / 12.0,
    stepper = :lowstorage_rk2,
    cfl = 0.4
)

bcs = DomainBoundaries2D(
    x_min = PeriodicBoundary(),
    x_max = PeriodicBoundary(),
    y_min = ConductingWallBoundary(),
    y_max = ConductingWallBoundary()
)

# Advance at the explicit Vlasov CFL step with automatic Faraday subcycling and DG upwind field stabilization
for step in 1:100
    step!(
        sim;
        n_sub = :auto,
        eta = 0.005,
        eta_h = 0.001,
        upwind_fields = true,
        upwind_alpha_w = 0.5,
        apply_limiter = false,
        boundary_cond = bcs
    )
    if step % 20 == 0
        println("Completed step $step / 100 (t = $(round(sim.t, digits = 3)))")
    end
end

# Export macroscopic fields (Bx, By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Jz)
write_vtk_fields("gem_reconnection_fields", sim)

# Export ion velocity distribution function slice at the central X-point
write_vtk_vdf("gem_xpoint_vdf", sim, 8, 8)
```

---

## Reproduce with the example script

The snippet above is the short form. The full, runnable benchmark — with the two-component Harris equilibrium, conducting-wall boundaries, analytical 2D reconnection rate tracking, and VTK output — is

```bash
julia --project examples/gem_reconnection.jl
```

and can be driven programmatically:

```julia
include("examples/gem_reconnection.jl")
res = run_gem_reconnection(; t_end = 25.0, outdir = "gem_output")
```

---

## Physical Verification & Results

Below is the GEM reconnection state computed with `LingXiaoBoltz.jl`, showing the in-plane magnetic topology, out-of-plane Hall quadrupole $B_z$, and time evolution of the 2D reconnection rate $E_R(t)$ and reconnected flux $\Delta\psi(t)$:

![GEM Magnetic Reconnection Simulation](../assets/figures/fig_gem_reconnection.png)

*Figure 1: 2D3V GEM Magnetic Reconnection showing (a) reconnected magnetic flux contours overlaid on ion density $n/n_0$, (b) out-of-plane quadrupolar Hall magnetic field $B_z/B_0$, and (c) time evolution of the analytical 2D reconnection rate $E_R(t) = (B_0 v_A)^{-1}\,d\Delta\psi/dt$, Faraday electric-field rate $-(E_z(X) - E_z(O))/(B_0 v_A)$, and reconnected flux $\Delta\psi(t)$.*
