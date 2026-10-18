module PlottingRecipes

using CairoMakie
using ReadVTK
using VlasovDG

export plot_bow_shock, plot_gem_reconnection,
       plot_mini_magnetosphere_3d, plot_lunar_wake_3d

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
    ax2 = Axis(fig[1, 3], title = "(b) Shock Profile (y = 0)",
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

    fig = Figure(size = (1200, 380), fontsize = 14)

    # Panel (a): Density n(x, y) with in-plane magnetic streamlines
    ax1 = Axis(fig[1, 1], title = "(a) Magnetic Topology & Density",
               xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect())
    hm1 = heatmap!(ax1, x, y, n, colormap = :viridis)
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

end # module PlottingRecipes
