# Visualization & I/O

`VlasovDG.jl` provides production data management pipelines for checkpointing, bitwise restarts, and scientific visualization using ParaView.

---

## 1. JLD2 Checkpoint & Restart Pipeline

Long-running simulations on supercomputing clusters require periodic checkpointing to protect against job walltime limits or node failures.

### Saving a Checkpoint
Save the complete state of a `Simulation` struct to an HDF5-compatible JLD2 file:

```julia
using VlasovDG

# Save checkpoint at current step
save_checkpoint(sim, "checkpoint_step_1000.jld2")
```

The checkpoint archives:
- Physical time $t$ and current step count.
- Macroscopic fields $\mathbf{B}, \mathbf{E}, n, \mathbf{u}, \psi$.
- Phase-space block pool, active block indices, and distribution tensor $f$.
- Spatial and velocity grid extents and boundary settings.

### Restarting a Simulation
Restarting a simulation from a saved checkpoint:

```julia
# Restore simulation exactly
sim_restarted = load_checkpoint("checkpoint_step_1000.jld2", CPU())

# Verify numerical identity
println("Resumed at time t = ", sim_restarted.t)
```

Numerical comparisons between uninterrupted runs and restarted runs confirm **bitwise numerical identity ($< 10^{-14}$ difference)** across both dense and dynamically adaptive block-sparse topologies.

---

## 2. ParaView VTK Export

Macroscopic plasma fields and 3D velocity distribution functions are exported to standard XML Rectilinear Grid files (`.vtr`) using `WriteVTK.jl`.

### Exporting Macroscopic Fields
Export 1D or 2D spatial fields:

```julia
# Exports fields to "fields_0050.vtr"
write_vtk_fields(sim, "fields_0050")
```

The exported file contains:
- **Magnetic Field:** Vectors $\mathbf{B} = (B_x, B_y, B_z)$ and magnitude $\|\mathbf{B}\|$.
- **Electric Field:** Vectors $\mathbf{E} = (E_x, E_y, E_z)$.
- **Moments:** Ion density $n$ and bulk velocity vectors $\mathbf{u} = (u_x, u_y, u_z)$.
- **Divergence Cleaning:** GLM scalar potential $\psi$.
- **Current Density:** Out-of-plane current sheet $J_z = \frac{\partial B_y}{\partial x} - \frac{\partial B_x}{\partial y}$.

### Exporting 3D Velocity Distribution Functions (VDFs)
To inspect kinetic features (such as reflected ion beams at shocks or non-gyrotropic crescents at magnetic reconnection X-points), export the 3D velocity space at a specific spatial cell $(ix, iy)$:

```julia
# Export 3D ion VDF at spatial cell (ix=16, iy=8) to "vdf_xpoint.vtr"
write_vtk_vdf(sim, "vdf_xpoint", 16, 8)
```

---

## 3. Visualizing in ParaView

ParaView is an open-source, multi-platform data analysis and visualization application:

```text
1. File -> Open -> Select "fields_0050.vtr" or "vdf_xpoint.vtr" -> Click Apply.
2. For 2D Fields:
   - Surface representation colored by "B_z" or "J_z" to visualize the Hall quadrupole.
   - Add "Stream Tracer" filter on vector field "B" to view magnetic field lines and islands.
3. For 3D VDFs:
   - Select Representation -> "Volume" or apply "Contour" filter at f = 0.05.
   - Observe ion gyrophase bunches, crescents, and ring beams in velocity space (vx, vy, vz).
```

---

## 4. Pure-Julia Scientific Visualization (`ReadVTK.jl` & `CairoMakie.jl`)

While ParaView is ideal for interactive GUI exploration, automated workflows, publications, and continuous integration (CI) benefit from a **100% headless pure-Julia visualization stack**.

`VlasovDG.jl` provides built-in utilities to read rectilinear VTK datasets into standard Julia numerical arrays:

```julia
using VlasovDG
using CairoMakie

# Ingest exported VTK fields into native Julia dictionaries and coordinate ranges
data = load_vtk_fields("fields_0050.vtr")

x = data[:x]       # 1D coordinate array (Nx,)
y = data[:y]       # 1D coordinate array (Ny,)
n = data["n"]      # 2D density array (Nx, Ny)
Bz = data["B_z"]   # 2D magnetic component (Nx, Ny)
Bx = data["B"][:, :, 1]  # In-plane magnetic vector
By = data["B"][:, :, 2]
```

### Loading 3D Velocity Distribution Functions

Ingest 3D ion VDF volumes exported from any spatial cell:

```julia
vdf_data = load_vtk_vdf("vdf_xpoint.vtr")

vx = vdf_data[:vx] # 1D velocity coordinate array (Nvx,)
vy = vdf_data[:vy] # 1D velocity coordinate array (Nvy,)
vz = vdf_data[:vz] # 1D velocity coordinate array (Nvz,)
f  = vdf_data["f"] # 3D distribution function array (Nvx, Nvy, Nvz)
```

### Rendering Publication-Quality Figures with CairoMakie & UniformStreamlines

Using `CairoMakie.jl` alongside [`UniformStreamlines.jl`](https://github.com/antoniosgeme/UniformStreamlines.jl), you can generate vector or high-DPI raster graphics with evenly-spaced magnetic field lines and flow streamlines. Unlike conventional Runge–Kutta streamplot routines that tend to over-cluster lines in high-field regions while leaving sparse voids elsewhere, `UniformStreamlines.jl` uses the **Jobard–Lefer algorithm** to guarantee uniform line spacing and supports directional arrowheads along streamlines:

```julia
using CairoMakie
using UniformStreamlines

# Create figure with publication theme
fig = Figure(size = (900, 600), fontsize = 14)
ax = Axis(fig[1, 1],
    title = "GEM Reconnection: Out-of-Plane Quadrupole Hall Field B_z",
    xlabel = "x / d_i", ylabel = "y / d_i"
)

# Render 2D Hall field heatmap with diverging colormap
hm = heatmap!(ax, x, y, Bz, colormap = :RdBu_r)
Colorbar(fig[1, 2], hm, label = "B_z / B_0")

# Compute evenly-spaced streamlines from in-plane magnetic vector components
str = evenstream(x, y, Bx, By; min_density = 3, max_density = 6)

# Overlay streamlines with directional arrows indicating magnetic field polarity
streamlines!(ax, str; color = :black, linewidth = 1.2, with_arrows = true)

save("gem_hall_field.png", fig, px_per_unit = 2)
```

#### Key Capabilities of Evenly-Spaced Streamlines
- **Uniform Spacing:** Automatically adapts streamline density via `min_density` (seeding grid resolution) and `max_density` (collision distance threshold), avoiding visual clutter.
- **Directional Polarity:** Pass `with_arrows = true` to render arrowheads with uniform arc-length spacing along field lines.
- **Targeted Feature Seeding:** Supply explicit starting coordinates via `seeds = (xs_seed, ys_seed)` to trace critical physical structures such as reconnection separatrices, X-lines, or bow shock ramps.
- **3D Vector Fields:** Natively extends to 3D simulation volumes via `evenstream(x, y, z, Bx, By, Bz)` for global 3D planetary and mini-magnetosphere simulations.

### Interactive Tutorials and Demonstrations

For complete, step-by-step runnable examples generating publication-quality figures with CairoMakie, see the [Interactive Tutorials & Demos](demos/velocity_rotation.md) section of this documentation:
- [Velocity Space Gyration](demos/velocity_rotation.md)
- [Circularly Polarized Alfvén Wave](demos/alfven_wave.md)
- [1D Collisionless Hybrid Shock Tube](demos/shock_tube.md)
- [2D Supersonic Plasma Flow Past Obstacle](demos/flow_past_obstacle_2d.md)

