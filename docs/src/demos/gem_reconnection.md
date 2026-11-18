# GEM Magnetic Reconnection Challenge

Magnetic reconnection is a fundamental plasma process where magnetic topology reorganizes, converting stored magnetic energy into plasma kinetic and thermal energy. In kinetic-ion / fluid-electron hybrid models, ion decoupling in the diffusion region generates characteristic Hall magnetic quadrupoles ($B_z$) and fast reconnection rates ($E_R \approx 0.1$).

---

## Physical Problem Setup

The canonical Geospace Environmental Modeling (GEM) challenge (Birn et al., 2001) models reconnection in a 2D Harris current sheet:

- **Magnetic Field:**
  $$\mathbf{B}_0(y) = B_0 \tanh\left(\frac{y}{\lambda}\right) \hat{\mathbf{x}}$$
  with half-width $\lambda = 0.5\,d_i$ and asymptotic field $B_0 = 1.0$.
- **Plasma Density:**
  $$n_0(y) = n_c \operatorname{sech}^2\left(\frac{y}{\lambda}\right) + n_b$$
  with sheet core density $n_c = 1.0$ and background density $n_b = 0.2$.
- **Magnetic Perturbation:**
  $$\psi(x, y) = \psi_0 \cos\left(\frac{2\pi x}{L_x}\right) \cos\left(\frac{\pi y}{L_y}\right), \qquad \mathbf{B}_{\text{pert}} = \nabla \times (\psi \hat{\mathbf{z}})$$
  where $\psi_0 = 0.1\,B_0 d_i$.

---

## Runnable Julia Code

```julia
using LingXiaoDG

# Create 2D3V hybrid simulation with Dedner GLM divergence cleaning
sim = Simulation(
    CPU();
    dim = 2,
    Nx = 64, Ny = 32,
    x_bounds = (-12.8, 12.8),
    y_bounds = (-6.4, 6.4),
    Nv = (8, 8, 8),
    v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    cfl = 0.3
)

# Step the 2D hybrid reconnection system
dt = 0.05
for step in 1:200
    step!(sim; dt = dt)
    if step % 20 == 0
        println("Completed step $step / 200")
    end
end

# Export macroscopic fields (Bx, By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Jz)
write_vtk_fields(sim, "gem_reconnection_fields")

# Export ion velocity distribution function slice at the central X-point
write_vtk_vdf(sim, "gem_xpoint_vdf", 32, 16)
```

---

## Reproduce with the example script

The snippet above is the short form. The full, runnable benchmark — with the Harris equilibrium, the
quadrupole perturbation, VTK output and per-step diagnostics — is

```bash
julia --project examples/gem_reconnection.jl
```

and can be driven programmatically:

```julia
include("examples/gem_reconnection.jl")
run_gem_reconnection(; n_steps = 20, outdir = "gem_output")
```

---

## Physical Verification & Results

Below is the verified GEM reconnection state computed with `LingXiaoDG.jl`, showing the in-plane magnetic topology and the out-of-plane Hall quadrupole $B_z$:

![GEM Magnetic Reconnection Simulation](../assets/figures/fig_gem_reconnection.png)

*Figure 1: High-resolution diagnostic fields of 2D GEM Reconnection showing (a) magnetic field lines overlaid on ion density $n/n_0$, and (b) out-of-plane quadrupolar Hall magnetic field $B_z/B_0$ generated in the ion diffusion region.*
