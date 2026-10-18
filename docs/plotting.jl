module PlottingRecipes

using CairoMakie
using ReadVTK
using VlasovDG

export plot_bow_shock, plot_gem_reconnection,
       plot_mini_magnetosphere_3d, plot_lunar_wake_3d,
       plot_demo_velocity_rotation, plot_demo_alfven_wave,
       plot_demo_shock_tube, plot_demo_obstacle_2d

"""
    compute_magnetic_flux(x, y, Bx, By)

Reconstruct 2D in-plane magnetic flux function Psi(x, y) such that B = (∂Psi/∂y, -∂Psi/∂x, 0)
via path integration of the divergence-free magnetic field.
"""
function compute_magnetic_flux(x::AbstractVector{FT}, y::AbstractVector{FT}, Bx::AbstractMatrix{FT}, By::AbstractMatrix{FT}) where {FT}
    Nx, Ny = length(x), length(y)
    Psi = zeros(FT, Nx, Ny)
    iy_mid = argmin(abs.(y))
    # 1. Integrate -By along x at y = y[iy_mid]
    for ix in 2:Nx
        Psi[ix, iy_mid] = Psi[ix-1, iy_mid] - 0.5 * (By[ix-1, iy_mid] + By[ix, iy_mid]) * (x[ix] - x[ix-1])
    end
    # 2. Integrate Bx along y for each x
    for iy in (iy_mid + 1):Ny
        for ix in 1:Nx
            Psi[ix, iy] = Psi[ix, iy-1] + 0.5 * (Bx[ix, iy-1] + Bx[ix, iy]) * (y[iy] - y[iy-1])
        end
    end
    for iy in (iy_mid - 1):-1:1
        for ix in 1:Nx
            Psi[ix, iy] = Psi[ix, iy+1] - 0.5 * (Bx[ix, iy+1] + Bx[ix, iy]) * (y[iy+1] - y[iy])
        end
    end
    return Psi
end

"""
    plot_bow_shock(fields_vtr::String, vdf_vtr::String, output_png::String)

Generate publication-quality 3-panel figure for the 2D collisionless bow shock benchmark:
(a) 2D density heatmap n(x, y),
(b) 1D shock cutline profile comparing density n and magnetic field |B|,
(c) Probed 2D velocity distribution slice f(vx, vy) showing reflected ion crescents.
"""
function plot_bow_shock(fields_vtr::String, vdf_vtr::String, output_png::String)
    fields_data = load_vtk_fields(fields_vtr)
    vdf_data = load_vtk_vdf(vdf_vtr)

    x = fields_data.coords.x
    y = fields_data.coords.y
    n = fields_data.fields["n"]
    B_mag = fields_data.fields["B_mag"]

    fig = Figure(size = (1200, 380), fontsize = 14)

    # Panel (a): 2D Density Heatmap
    ax1 = Axis(fig[1, 1], title = "(a) Plasma Density n(x, y)",
               xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm1 = heatmap!(ax1, x, y, n, colormap = :inferno)
    Colorbar(fig[1, 2], hm1, label = "n / n_0")

    # Panel (b): 1D Cutline Profile across shock front
    y_mid_idx = length(y) ÷ 2
    y_val = round(y[y_mid_idx], digits=1)
    ax2 = Axis(fig[1, 3], title = "(b) Shock Profile (y = $(y_val) d_i)",
               xlabel = "x / d_i", ylabel = "Normalized Amplitude")
    lines!(ax2, x, n[:, y_mid_idx], label = "Density n/n_0", color = :firebrick, linewidth = 2.5)
    lines!(ax2, x, B_mag[:, y_mid_idx], label = "Magnetic |B|/B_0", color = :navy, linewidth = 2.5)
    axislegend(ax2, position = :lt)

    # Panel (c): Velocity Distribution Function slice f(vx, vy)
    vx = vdf_data.vcoords.vx
    vy = vdf_data.vcoords.vy
    vz = vdf_data.vcoords.vz
    vz_mid = length(vz) ÷ 2
    f_slice = vdf_data.f[:, :, vz_mid]

    ax3 = Axis(fig[1, 4], title = "(c) Ion VDF f(v_x, v_y) at Shock",
               xlabel = "v_x / v_A", ylabel = "v_y / v_A", aspect = DataAspect())
    hm3 = heatmap!(ax3, vx, vy, f_slice, colormap = :plasma)
    Colorbar(fig[1, 5], hm3, label = "f(v_x, v_y)")

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_gem_reconnection(fields_vtr::String, vdf_vtr::String, output_png::String)

Generate publication-quality 3-panel figure for the GEM magnetic reconnection benchmark:
(a) Current density Jz(x, y) with magnetic field streamlines,
(b) Hall quadrupole magnetic field Bz(x, y) with diverging colormap,
(c) Probed non-gyrotropic ion VDF slice f(vx, vz) at the central X-line.
"""
function plot_gem_reconnection(fields_vtr::String, vdf_vtr::String, output_png::String)
    fields_data = load_vtk_fields(fields_vtr)
    vdf_data = load_vtk_vdf(vdf_vtr)

    x = fields_data.coords.x
    y = fields_data.coords.y
    Bz = fields_data.fields["Bz"]
    Bx = fields_data.fields["Bx"]
    By = fields_data.fields["By"]
    n  = fields_data.fields["n"]

    Psi = compute_magnetic_flux(x, y, Bx, By)

    fig = Figure(size = (1200, 380), fontsize = 14)

    # Panel (a): Density n(x, y) with overlaid in-plane magnetic flux surfaces
    ax1 = Axis(fig[1, 1], title = "(a) Magnetic Topology & Density",
               xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm1 = heatmap!(ax1, x, y, n, colormap = :viridis)
    contour!(ax1, x, y, Psi, levels = 16, color = :white, linewidth = 1.2)
    Colorbar(fig[1, 2], hm1, label = "n / n_0")

    # Panel (b): Hall Quadrupole Bz
    max_abs_Bz = max(maximum(abs, Bz), 1e-4)
    ax2 = Axis(fig[1, 3], title = "(b) Hall Quadrupole B_z",
               xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm2 = heatmap!(ax2, x, y, Bz, colormap = :balance,
                   colorrange = (-max_abs_Bz, max_abs_Bz))
    Colorbar(fig[1, 4], hm2, label = "B_z / B_0")

    # Panel (c): Ion VDF slice f(vx, vz) at X-line
    vx = vdf_data.vcoords.vx
    vy = vdf_data.vcoords.vy
    vz = vdf_data.vcoords.vz
    vy_mid = length(vy) ÷ 2
    f_slice = vdf_data.f[:, vy_mid, :]

    ax3 = Axis(fig[1, 5], title = "(c) X-line Ion VDF f(v_x, v_z)",
               xlabel = "v_x / v_A", ylabel = "v_z / v_A", aspect = DataAspect())
    hm3 = heatmap!(ax3, vx, vz, f_slice, colormap = :plasma)
    Colorbar(fig[1, 6], hm3, label = "f(v_x, v_z)")

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_mini_magnetosphere_3d(fields_vtr::String, output_png::String)

Generate 2-panel figure for the 3D Global Mini-Magnetosphere benchmark:
(a) Equatorial cut (z = 0) of total magnetic field |B_tot|,
(b) Polar meridian cut (y = 0) showing dipole funnel and obstacle shielding.
"""
function plot_mini_magnetosphere_3d(fields_vtr::String, output_png::String)
    fields_data = load_vtk_fields(fields_vtr)

    x = fields_data.coords.x
    y = fields_data.coords.y
    z = fields_data.coords.z
    B_mag = fields_data.fields["B_mag"]
    n = fields_data.fields["n"]

    fig = Figure(size = (900, 400), fontsize = 14)

    # Panel (a): Equatorial Cut (z = 0)
    z_mid = length(z) ÷ 2
    B_eq = B_mag[:, :, z_mid]
    ax1 = Axis(fig[1, 1], title = "(a) Equatorial Cut (z = 0): |B_tot|",
               xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm1 = heatmap!(ax1, x, y, B_eq, colormap = :inferno)
    Colorbar(fig[1, 2], hm1, label = "|B_tot| / B_0")

    # Panel (b): Polar Meridian Cut (y = 0): Density n
    y_mid = length(y) ÷ 2
    n_polar = n[:, y_mid, :]
    ax2 = Axis(fig[1, 3], title = "(b) Polar Cut (y = 0): Density n",
               xlabel = "x / d_i", ylabel = "z / d_i", aspect = DataAspect())
    hm2 = heatmap!(ax2, x, z, n_polar, colormap = :viridis)
    Colorbar(fig[1, 4], hm2, label = "n / n_0")

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_lunar_wake_3d(fields_vtr::String, output_png::String)

Generate 2-panel figure for the 3D Lunar Wake Cavity benchmark:
(a) Equatorial cut (z = 0) of plasma density showing the shadow cavity,
(b) 1D center-line profile n(x, 0, 0) across obstacle core and wake.
"""
function plot_lunar_wake_3d(fields_vtr::String, output_png::String)
    fields_data = load_vtk_fields(fields_vtr)

    x = fields_data.coords.x
    y = fields_data.coords.y
    z = fields_data.coords.z
    n = fields_data.fields["n"]

    fig = Figure(size = (900, 380), fontsize = 14)

    # Panel (a): Equatorial Density Cut (z = 0)
    z_mid = length(z) ÷ 2
    n_eq = n[:, :, z_mid]
    ax1 = Axis(fig[1, 1], title = "(a) Wake Cavity n(x, y, z=0)",
               xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm1 = heatmap!(ax1, x, y, n_eq, colormap = :viridis)
    Colorbar(fig[1, 2], hm1, label = "n / n_0")

    # Panel (b): 1D Center-line Profile n(x, 0, 0)
    y_mid = length(y) ÷ 2
    n_center = n[:, y_mid, z_mid]
    ax2 = Axis(fig[1, 3], title = "(b) Center-line Profile n(x, 0, 0)",
               xlabel = "x / d_i", ylabel = "Density n / n_0")
    lines!(ax2, x, n_center, color = :teal, linewidth = 2.5, label = "Density n(x)")
    axislegend(ax2, position = :lt)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_velocity_rotation(res, output_png::String)

Generate publication-quality 4-panel figure for velocity-space gyration:
(a) f(vx, vy) at t = 0
(b) f(vx, vy) at t = 1/4 tau_ci
(c) f(vx, vy) at t = 1/2 tau_ci
(d) f(vx, vy) at t = tau_ci with overlaid circular gyro-orbit trajectory.
"""
function plot_demo_velocity_rotation(res, output_png::String)
    fig = Figure(size = (1200, 340), fontsize = 14)
    vx, vy = res.vx, res.vy

    # Circle for analytical orbit
    r_orbit = Float64(get(res.sim.metadata, "u0", 1.5))
    theta = range(0, 2π, length=100)
    xc = r_orbit .* cos.(theta)
    yc = r_orbit .* sin.(theta)

    max_f = maximum(res.f0)

    # Panel (a): t = 0
    ax1 = Axis(fig[1, 1], title = "(a) t = 0.00 τ_ci", xlabel = "v_x", ylabel = "v_y", aspect = DataAspect())
    heatmap!(ax1, vx, vy, res.f0, colormap = :plasma, colorrange = (0.0, max_f))
    lines!(ax1, xc, yc, color = :cyan, linestyle = :dash, linewidth = 1.5)

    # Panel (b): t = 1/4 tau
    ax2 = Axis(fig[1, 2], title = "(b) t = 0.25 τ_ci", xlabel = "v_x", ylabel = "v_y", aspect = DataAspect())
    heatmap!(ax2, vx, vy, res.f1, colormap = :plasma, colorrange = (0.0, max_f))
    lines!(ax2, xc, yc, color = :cyan, linestyle = :dash, linewidth = 1.5)

    # Panel (c): t = 1/2 tau
    ax3 = Axis(fig[1, 3], title = "(c) t = 0.50 τ_ci", xlabel = "v_x", ylabel = "v_y", aspect = DataAspect())
    heatmap!(ax3, vx, vy, res.f2, colormap = :plasma, colorrange = (0.0, max_f))
    lines!(ax3, xc, yc, color = :cyan, linestyle = :dash, linewidth = 1.5)

    # Panel (d): t = tau
    ax4 = Axis(fig[1, 4], title = "(d) t = 1.00 τ_ci (Full Orbit)", xlabel = "v_x", ylabel = "v_y", aspect = DataAspect())
    hm4 = heatmap!(ax4, vx, vy, res.f3, colormap = :plasma, colorrange = (0.0, max_f))
    lines!(ax4, xc, yc, color = :cyan, linestyle = :dash, linewidth = 1.5)
    Colorbar(fig[1, 5], hm4, label = "f(v_x, v_y)")

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_alfven_wave(res, output_png::String)

Generate 3-panel figure for circularly polarized Alfvén wave propagation:
(a) Transverse magnetic field By(x) at t=0 vs t=t_final
(b) Transverse magnetic field Bz(x) at t=0 vs t=t_final
(c) Transverse hodogram in (By, Bz) plane verifying circular polarization.
"""
function plot_demo_alfven_wave(res, output_png::String)
    fig = Figure(size = (1100, 340), fontsize = 14)
    x = res.x

    # Panel (a): By(x)
    ax1 = Axis(fig[1, 1], title = "(a) Transverse Field B_y(x)", xlabel = "x / d_i", ylabel = "B_y / B_0")
    lines!(ax1, x, res.By0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = "t = 0")
    lines!(ax1, x, res.By, color = :firebrick, linewidth = 2.5, label = "t = $(round(res.t_final, digits=2))")
    axislegend(ax1, position = :rt)

    # Panel (b): Bz(x)
    ax2 = Axis(fig[1, 2], title = "(b) Transverse Field B_z(x)", xlabel = "x / d_i", ylabel = "B_z / B_0")
    lines!(ax2, x, res.Bz0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = "t = 0")
    lines!(ax2, x, res.Bz, color = :navy, linewidth = 2.5, label = "t = $(round(res.t_final, digits=2))")
    axislegend(ax2, position = :rt)

    # Panel (c): Transverse hodogram (By vs Bz)
    ax3 = Axis(fig[1, 3], title = "(c) Transverse Hodogram (B_y, B_z)", xlabel = "B_y / B_0", ylabel = "B_z / B_0", aspect = DataAspect())
    lines!(ax3, res.By0, res.Bz0, color = :gray50, linestyle = :dash, linewidth = 1.5, label = "t = 0")
    lines!(ax3, res.By, res.Bz, color = :purple, linewidth = 2.5, label = "Final Helix")
    axislegend(ax3, position = :lt)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_shock_tube(res, output_png::String)

Generate 3-panel figure for 1D hybrid shock tube:
(a) Density n(x) comparing initial state and shock profile
(b) Transverse magnetic field By(x) showing Rankine-Hugoniot jump
(c) Ion bulk velocity ux(x) showing accelerated downstream flow.
"""
function plot_demo_shock_tube(res, output_png::String)
    fig = Figure(size = (1100, 340), fontsize = 14)
    x = res.x

    # Panel (a): Density n(x)
    ax1 = Axis(fig[1, 1], title = "(a) Plasma Density n(x)", xlabel = "x / d_i", ylabel = "n / n_0")
    lines!(ax1, x, res.n0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = "t = 0")
    lines!(ax1, x, res.n, color = :firebrick, linewidth = 2.5, label = "t = $(round(res.t_final, digits=2))")
    axislegend(ax1, position = :rt)

    # Panel (b): By(x)
    ax2 = Axis(fig[1, 2], title = "(b) Transverse Field B_y(x)", xlabel = "x / d_i", ylabel = "B_y / B_0")
    lines!(ax2, x, res.By0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = "t = 0")
    lines!(ax2, x, res.By, color = :navy, linewidth = 2.5, label = "t = $(round(res.t_final, digits=2))")
    axislegend(ax2, position = :rb)

    # Panel (c): Bulk velocity ux(x)
    ax3 = Axis(fig[1, 3], title = "(c) Ion Bulk Velocity u_x(x)", xlabel = "x / d_i", ylabel = "u_x / v_A")
    lines!(ax3, x, res.ux, color = :teal, linewidth = 2.5, label = "Flow Velocity")
    axislegend(ax3, position = :rt)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_obstacle_2d(res, output_png::String)

Generate 3-panel figure for 2D supersonic flow past an immersed cylindrical obstacle:
(a) 2D density heatmap n(x, y) with overlaid circular obstacle body
(b) 2D magnetic magnitude |B|(x, y) showing dayside pileup and draping
(c) 1D axial cutline n(x, y=0) across the bow shock, obstacle standoff, and wake cavity.
"""
function plot_demo_obstacle_2d(res, output_png::String)
    fig = Figure(size = (1200, 360), fontsize = 14)
    x = res.x
    y = res.y

    # Circle representing obstacle
    obs = res.obstacle
    theta = range(0, 2π, length=100)
    xc = obs.center[1] .+ obs.radius .* cos.(theta)
    yc = obs.center[2] .+ obs.radius .* sin.(theta)

    # Panel (a): 2D Density Heatmap
    ax1 = Axis(fig[1, 1], title = "(a) Plasma Density n(x, y)", xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm1 = heatmap!(ax1, x, y, res.n, colormap = :inferno)
    lines!(ax1, xc, yc, color = :white, linewidth = 2.0)
    Colorbar(fig[1, 2], hm1, label = "n / n_0")

    # Panel (b): 2D Magnetic Field Magnitude
    ax2 = Axis(fig[1, 3], title = "(b) Magnetic Field |B|(x, y)", xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm2 = heatmap!(ax2, x, y, res.B_mag, colormap = :plasma)
    lines!(ax2, xc, yc, color = :white, linewidth = 2.0)
    Colorbar(fig[1, 4], hm2, label = "|B| / B_0")

    # Panel (c): 1D Cutline along y = 0
    y_mid = argmin(abs.(y .- obs.center[2]))
    ax3 = Axis(fig[1, 5], title = "(c) Cutline Profile (y = 0)", xlabel = "x / d_i", ylabel = "Amplitude")
    lines!(ax3, x, res.n[:, y_mid], color = :firebrick, linewidth = 2.5, label = "Density n/n_0")
    lines!(ax3, x, res.B_mag[:, y_mid], color = :navy, linewidth = 2.5, label = "Magnetic |B|/B_0")
    vlines!(ax3, [obs.center[1] - obs.radius, obs.center[1] + obs.radius], color = :gray60, linestyle = :dash, label = "Obstacle Core")
    axislegend(ax3, position = :rt)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module PlottingRecipes
