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
