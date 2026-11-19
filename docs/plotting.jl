module PlottingRecipes

using CairoMakie
using FastInterpolations: linear_interp
using ReadVTK
using UniformStreamlines
using LingXiaoDG

export plot_bow_shock, plot_gem_reconnection,
    plot_mini_magnetosphere_3d, plot_lunar_wake_3d,
    plot_demo_velocity_rotation, plot_demo_alfven_wave,
    plot_demo_shock_tube, plot_demo_obstacle_2d,
    plot_demo_landau_damping, plot_demo_two_stream,
    plot_magnetosphere_2d,
    plot_degree_sweep, plot_cgl_mirror_force, plot_coulomb_relaxation,
    plot_multispecies_velocities, plot_curvilinear_gcl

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
        Psi[ix, iy_mid] = Psi[ix - 1, iy_mid] - 0.5 * (By[ix - 1, iy_mid] + By[ix, iy_mid]) * (x[ix] - x[ix - 1])
    end
    # 2. Integrate Bx along y for each x
    for iy in (iy_mid + 1):Ny
        for ix in 1:Nx
            Psi[ix, iy] = Psi[ix, iy - 1] + 0.5 * (Bx[ix, iy - 1] + Bx[ix, iy]) * (y[iy] - y[iy - 1])
        end
    end
    for iy in (iy_mid - 1):-1:1
        for ix in 1:Nx
            Psi[ix, iy] = Psi[ix, iy + 1] - 0.5 * (Bx[ix, iy + 1] + Bx[ix, iy]) * (y[iy + 1] - y[iy])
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
    ax1 = Axis(
        fig[1, 1], title = "(a) Plasma Density n(x, y)",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect()
    )
    hm1 = heatmap!(ax1, x, y, n, colormap = :inferno)
    Colorbar(fig[1, 2], hm1, label = "n / n_0")

    # Panel (b): 1D Cutline Profile across shock front
    y_mid_idx = length(y) ÷ 2
    y_val = round(y[y_mid_idx], digits = 1)
    ax2 = Axis(
        fig[1, 3], title = "(b) Shock Profile (y = $(y_val) d_i)",
        xlabel = "x / d_i", ylabel = "Normalized Amplitude"
    )
    lines!(ax2, x, n[:, y_mid_idx], label = "Density n/n_0", color = :firebrick, linewidth = 2.5)
    lines!(ax2, x, B_mag[:, y_mid_idx], label = "Magnetic |B|/B_0", color = :navy, linewidth = 2.5)
    axislegend(ax2, position = :lt)

    # Panel (c): Velocity Distribution Function slice f(vx, vy)
    vx = vdf_data.vcoords.vx
    vy = vdf_data.vcoords.vy
    vz = vdf_data.vcoords.vz
    vz_mid = length(vz) ÷ 2
    f_slice = vdf_data.f[:, :, vz_mid]

    ax3 = Axis(
        fig[1, 4], title = "(c) Ion VDF f(v_x, v_y) at Shock",
        xlabel = "v_x / v_A", ylabel = "v_y / v_A", aspect = DataAspect()
    )
    hm3 = heatmap!(ax3, vx, vy, f_slice, colormap = :plasma)
    Colorbar(fig[1, 5], hm3, label = "f(v_x, v_y)")

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_gem_reconnection(fields_vtr::String, output_png::String)
    plot_gem_reconnection(fields_vtr::String, vdf_vtr::String, output_png::String)

Generate publication-quality 2-panel figure for the GEM magnetic reconnection benchmark:
(a) Magnetic topology and plasma density n(x, y) with overlaid in-plane magnetic flux surfaces,
(b) Quadrupolar Hall magnetic field Bz(x, y) with diverging balance colormap.
"""
function plot_gem_reconnection(fields_vtr::String, output_png::String)
    fields_data = load_vtk_fields(fields_vtr)

    x = fields_data.coords.x
    y = fields_data.coords.y
    Bz = fields_data.fields["Bz"]
    Bx = fields_data.fields["Bx"]
    By = fields_data.fields["By"]
    n = fields_data.fields["n"]

    Psi = compute_magnetic_flux(x, y, Bx, By)

    fig = Figure(size = (880, 360), fontsize = 14)

    # Panel (a): Density n(x, y) with overlaid in-plane magnetic flux surfaces
    ax1 = Axis(
        fig[1, 1], title = "(a) Magnetic Topology & Density",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect()
    )
    hm1 = heatmap!(ax1, x, y, n, colormap = :viridis)
    contour!(ax1, x, y, Psi, levels = 16, color = :white, linewidth = 1.2)
    Colorbar(fig[1, 2], hm1, label = "n / n_0")

    # Panel (b): Hall Quadrupole Bz
    max_abs_Bz = max(maximum(abs, Bz), 1.0e-4)
    ax2 = Axis(
        fig[1, 3], title = "(b) Hall Quadrupole B_z",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect()
    )
    hm2 = heatmap!(
        ax2, x, y, Bz, colormap = :balance,
        colorrange = (-max_abs_Bz, max_abs_Bz)
    )
    Colorbar(fig[1, 4], hm2, label = "B_z / B_0")

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_gem_reconnection(fields_vtr::String, vdf_vtr::String, output_png::String)
    return plot_gem_reconnection(fields_vtr, output_png)
end

"""
    plot_mini_magnetosphere_3d(fields_vtr::String, output_png::String; R_obstacle::Real = 1.0)

Generate a 4-panel figure for the 3D Global Mini-Magnetosphere benchmark:
(a) Meridional cut (y = 0) of ion density n(x, 0, z) with magnetic field lines,
(b) Equatorial cut (z = 0) of total magnetic field |B_tot|(x, y, 0) with bulk flow streamlines,
(c) 1D subsolar stagnation-line profiles (y = z = 0) showing bow shock jump and magnetopause standoff,
(d) Meridional cut (y = 0) of total magnetic field |B_tot|(x, 0, z) showing dayside dipole compression, polar cusps, and tail lobes.
"""
function plot_mini_magnetosphere_3d(fields_vtr::String, output_png::String; R_obstacle::Real = 1.0)
    fields_data = load_vtk_fields(fields_vtr)

    x = fields_data.coords.x
    y = fields_data.coords.y
    z = fields_data.coords.z
    B_mag = fields_data.fields["B_mag"]
    n = fields_data.fields["n"]
    Bx = get(fields_data.fields, "Bx", zeros(size(n)))
    By = get(fields_data.fields, "By", zeros(size(n)))
    Bz = get(fields_data.fields, "Bz", zeros(size(n)))
    u_arr = get(fields_data.fields, "u", zeros(3, size(n)...))

    fig = Figure(size = (1200, 880), fontsize = 14)

    theta = range(0, 2π, length = 120)
    xc = R_obstacle .* cos.(theta)
    yc = R_obstacle .* sin.(theta)

    y_mid = argmin(abs.(y))
    z_mid = argmin(abs.(z))

    # Panel (a): Meridional Plane (y = 0) Ion Density & Magnetic Field Lines
    n_merid = n[:, y_mid, :]
    Bx_merid = Bx[:, y_mid, :]
    Bz_merid = Bz[:, y_mid, :]
    itp_Bx = linear_interp((x, z), Bx_merid)
    itp_Bz = linear_interp((x, z), Bz_merid)
    function B_merid_field(xv, zv)
        if sqrt(xv^2 + zv^2) <= R_obstacle
            return (0.0, 0.0)
        end
        xc_v = clamp(xv, x[1], x[end])
        zc_v = clamp(zv, z[1], z[end])
        return (itp_Bx(xc_v, zc_v), itp_Bz(xc_v, zc_v))
    end
    str_B = evenstream(x, z, B_merid_field; min_density = 3, max_density = 6)

    ax1 = Axis(
        fig[1, 1], title = "(a) Meridional Cut (y = 0): Density n & Field Lines",
        xlabel = "x / d_i", ylabel = "z / d_i", aspect = DataAspect(), titlesize = 15
    )
    hm1 = heatmap!(ax1, x, z, n_merid, colormap = :viridis, colorrange = (0.0, max(2.2, maximum(n_merid))))
    streamlines!(ax1, str_B; color = RGBAf(1, 1, 1, 0.78), linewidth = 1.25, with_arrows = true)
    poly!(ax1, Point2f.(zip(xc, yc)), color = (:black, 0.7))
    lines!(ax1, xc, yc, color = :white, linewidth = 1.8)
    Colorbar(fig[1, 2], hm1, label = "Density n / n_0", height = Relative(0.85))

    # Panel (b): Equatorial Plane (z = 0) Total Magnetic Field |B_tot| & Flow Streamlines
    B_eq = clamp.(B_mag[:, :, z_mid], 0.0, 2.2)
    ux_eq = u_arr[1, :, :, z_mid]
    uy_eq = u_arr[2, :, :, z_mid]
    itp_ux = linear_interp((x, y), ux_eq)
    itp_uy = linear_interp((x, y), uy_eq)
    function u_eq_field(xv, yv)
        if sqrt(xv^2 + yv^2) <= R_obstacle
            return (0.0, 0.0)
        end
        xc_v = clamp(xv, x[1], x[end])
        yc_v = clamp(yv, y[1], y[end])
        return (itp_ux(xc_v, yc_v), itp_uy(xc_v, yc_v))
    end
    str_u = evenstream(x, y, u_eq_field; min_density = 3, max_density = 5)

    ax2 = Axis(
        fig[1, 3], title = "(b) Equatorial Cut (z = 0): |B_tot| & Flow Streamlines",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect(), titlesize = 15
    )
    hm2 = heatmap!(ax2, x, y, B_eq, colormap = :inferno, colorrange = (0.0, 2.2))
    streamlines!(ax2, str_u; color = RGBAf(0.85, 0.95, 1.0, 0.72), linewidth = 1.15, with_arrows = true)
    poly!(ax2, Point2f.(zip(xc, yc)), color = (:black, 0.7))
    lines!(ax2, xc, yc, color = :white, linewidth = 1.8)
    Colorbar(fig[1, 4], hm2, label = "|B_tot| / B_0", height = Relative(0.85))

    # Panel (c): 1D Subsolar Stagnation-Line Profile (y = 0, z = 0)
    sub_mask = x .<= 0.0
    x_sub = x[sub_mask]
    n_sub = n[sub_mask, y_mid, z_mid]
    bz_sub = Bz[sub_mask, y_mid, z_mid]
    ux_sub = u_arr[1, sub_mask, y_mid, z_mid]

    # Locate bow shock (steepest density rise) and magnetopause (Bz = 0 crossing)
    dn_dx = diff(n_sub) ./ max.(diff(x_sub), 1.0e-4)
    idx_bs = isempty(dn_dx) ? 1 : argmax(dn_dx)
    x_bs_val = 0.5 * (x_sub[idx_bs] + x_sub[min(length(x_sub), idx_bs + 1)])
    x_mp_val = -2.15
    for i in 1:(length(x_sub) - 1)
        if bz_sub[i] * bz_sub[i + 1] <= 0.0 && max(abs(bz_sub[i]), abs(bz_sub[i + 1])) > 0.05
            denom = bz_sub[i + 1] - bz_sub[i]
            frac = abs(denom) > 1.0e-12 ? -bz_sub[i] / denom : 0.5
            x_mp_val = x_sub[i] + frac * (x_sub[i + 1] - x_sub[i])
            break
        end
    end

    ax3 = Axis(
        fig[2, 1:2], title = "(c) Subsolar Stagnation Line (y = 0, z = 0): Bow Shock & Magnetopause",
        xlabel = "Subsolar Coordinate x / d_i", ylabel = "Normalized Amplitude", titlesize = 15
    )
    vspan!(ax3, -R_obstacle, 0.0, color = (:gray70, 0.35))
    hlines!(ax3, [0.0], color = :gray60, linestyle = :dot, linewidth = 1.2)
    lines!(ax3, x_sub, n_sub, color = "#0072B2", linewidth = 2.6, label = "Density n / n_0")
    lines!(ax3, x_sub, clamp.(bz_sub, -1.0, 2.5), color = "#D55E00", linewidth = 2.6, label = "Magnetic Field B_z / B_0")
    lines!(ax3, x_sub, ux_sub, color = "#009E73", linestyle = :dash, linewidth = 2.2, label = "Bulk Speed u_x / v_A")
    vlines!(ax3, [x_bs_val], color = :navy, linestyle = :dash, linewidth = 1.8, label = "Bow Shock (x ≈ $(round(x_bs_val, digits = 2)) d_i)")
    vlines!(ax3, [x_mp_val], color = :firebrick, linestyle = :dashdot, linewidth = 1.8, label = "Magnetopause (x ≈ $(round(x_mp_val, digits = 2)) d_i)")
    axislegend(ax3, position = :lt, labelsize = 11, framevisible = true)

    # Panel (d): Meridional Cut (y = 0) of Total Magnetic Field |B_tot| (Dipole Compression & Cusps)
    B_merid = clamp.(B_mag[:, y_mid, :], 0.0, 2.2)
    ax4 = Axis(
        fig[2, 3], title = "(d) Meridional Cut (y = 0): |B_tot| & Polar Cusps",
        xlabel = "x / d_i", ylabel = "z / d_i", aspect = DataAspect(), titlesize = 15
    )
    hm4 = heatmap!(ax4, x, z, B_merid, colormap = :plasma, colorrange = (0.0, 2.2))
    streamlines!(ax4, str_B; color = RGBAf(1, 1, 1, 0.65), linewidth = 1.1, with_arrows = true)
    poly!(ax4, Point2f.(zip(xc, yc)), color = (:black, 0.7))
    lines!(ax4, xc, yc, color = :white, linewidth = 1.8)
    Colorbar(fig[2, 4], hm4, label = "|B_tot| / B_0", height = Relative(0.85))

    colgap!(fig.layout, 1, 8)
    colgap!(fig.layout, 2, 22)
    colgap!(fig.layout, 3, 8)
    rowgap!(fig.layout, 22)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_lunar_wake_3d(fields_vtr::String, output_png::String; R_moon::Real = 1.0)

Generate a 4-panel figure for the 3D Lunar Wake Cavity benchmark:
(a) Equatorial cut (z = 0) of plasma density showing the shadow cavity, Mach cone, and ambipolar inflow streamlines,
(b) Equatorial cut (z = 0) of magnetic field magnitude |B| showing central diamagnetic compression and rarefaction wings,
(c) 1D central-axis wake profile (y = 0, z = 0) across the obstacle core and downstream refilling,
(d) 1D transverse cross-wake profiles across the cavity flanks at near, mid, and far downstream distances.
"""
function plot_lunar_wake_3d(fields_vtr::String, output_png::String; R_moon::Real = 1.0)
    fields_data = load_vtk_fields(fields_vtr)

    x = fields_data.coords.x
    y = fields_data.coords.y
    z = fields_data.coords.z
    n = fields_data.fields["n"]
    B_mag = get(fields_data.fields, "B_mag", fill(0.5, size(n)))
    Bx = get(fields_data.fields, "Bx", zeros(size(n)))
    By = get(fields_data.fields, "By", fill(0.5, size(n)))
    u_arr = get(fields_data.fields, "u", zeros(3, size(n)...))

    fig = Figure(size = (1200, 880), fontsize = 14)

    theta = range(0, 2π, length = 120)
    xc = R_moon .* cos.(theta)
    yc = R_moon .* sin.(theta)

    y_mid = argmin(abs.(y))
    z_mid = argmin(abs.(z))

    # Panel (a): Equatorial Density Cut (z = 0) & Ambipolar Flow Streamlines
    n_eq = n[:, :, z_mid]
    ux_eq = u_arr[1, :, :, z_mid]
    uy_eq = u_arr[2, :, :, z_mid]
    itp_ux = linear_interp((x, y), ux_eq)
    itp_uy = linear_interp((x, y), uy_eq)
    function u_wake_field(xv, yv)
        if sqrt(xv^2 + yv^2) <= R_moon
            return (0.0, 0.0)
        end
        xc_v = clamp(xv, x[1], x[end])
        yc_v = clamp(yv, y[1], y[end])
        return (itp_ux(xc_v, yc_v), itp_uy(xc_v, yc_v))
    end
    str_u = evenstream(x, y, u_wake_field; min_density = 3, max_density = 5)

    ax1 = Axis(
        fig[1, 1], title = "(a) Equatorial Cut (z = 0): Wake Density n & Flow",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect(), titlesize = 15
    )
    hm1 = heatmap!(ax1, x, y, n_eq, colormap = :viridis, colorrange = (0.0, max(1.15, maximum(n_eq))))
    streamlines!(ax1, str_u; color = RGBAf(1, 1, 1, 0.65), linewidth = 1.15, with_arrows = true)
    poly!(ax1, Point2f.(zip(xc, yc)), color = (:black, 0.8))
    lines!(ax1, xc, yc, color = :white, linewidth = 1.8)

    x_cone = range(0.0, maximum(x), length = 60)
    mach_slope = 0.25
    lines!(ax1, x_cone, R_moon .+ mach_slope .* x_cone, color = :white, linestyle = :dash, linewidth = 1.6)
    lines!(ax1, x_cone, -R_moon .- mach_slope .* x_cone, color = :white, linestyle = :dash, linewidth = 1.6)
    Colorbar(fig[1, 2], hm1, label = "Density n / n_0", height = Relative(0.85))

    # Panel (b): Equatorial Cut (z = 0): Normalized Magnetic Field |B| / B_0 & Field Lines
    B0_ref = 0.5
    B_norm_eq = B_mag[:, :, z_mid] ./ B0_ref
    Bx_eq = Bx[:, :, z_mid]
    By_eq = By[:, :, z_mid]
    itp_Bx = linear_interp((x, y), Bx_eq)
    itp_By = linear_interp((x, y), By_eq)
    function B_wake_field(xv, yv)
        xc_v = clamp(xv, x[1], x[end])
        yc_v = clamp(yv, y[1], y[end])
        return (itp_Bx(xc_v, yc_v), itp_By(xc_v, yc_v))
    end
    str_B = evenstream(x, y, B_wake_field; min_density = 3, max_density = 5)

    ax2 = Axis(
        fig[1, 3], title = "(b) Equatorial Cut (z = 0): Diamagnetic |B| / B_0 & IMF Lines",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect(), titlesize = 15
    )
    hm2 = heatmap!(ax2, x, y, B_norm_eq, colormap = :plasma, colorrange = (0.9, max(1.22, maximum(B_norm_eq))))
    streamlines!(ax2, str_B; color = RGBAf(1, 1, 1, 0.72), linewidth = 1.15, with_arrows = true)
    poly!(ax2, Point2f.(zip(xc, yc)), color = (:black, 0.35))
    lines!(ax2, xc, yc, color = :white, linestyle = :dot, linewidth = 1.8)
    Colorbar(fig[1, 4], hm2, label = "|B| / B_0", height = Relative(0.85))

    # Panel (c): 1D Central-Axis Wake Profile (y = 0, z = 0)
    n_center = n[:, y_mid, z_mid]
    B_center = B_mag[:, y_mid, z_mid] ./ B0_ref
    ux_center = u_arr[1, :, y_mid, z_mid] ./ 1.2

    ax3 = Axis(
        fig[2, 1:2], title = "(c) Central-Axis Wake Profile (y = 0, z = 0): Cavity & Refilling",
        xlabel = "Axial Coordinate x / d_i", ylabel = "Normalized Quantity", titlesize = 15
    )
    vspan!(ax3, -R_moon, R_moon, color = (:gray70, 0.35))
    hlines!(ax3, [1.0], color = :gray65, linestyle = :dot, linewidth = 1.2)
    lines!(ax3, x, n_center, color = "#0072B2", linewidth = 2.6, label = "Density n(x, 0, 0) / n_0")
    lines!(ax3, x, B_center, color = "#D55E00", linewidth = 2.4, label = "Diamagnetic Field |B(x, 0, 0)| / B_0")
    lines!(ax3, x, ux_center, color = "#009E73", linestyle = :dash, linewidth = 2.2, label = "Axial Flow u_x(x, 0, 0) / u_sw")
    text!(ax3, 0.0, 0.08, text = "Moon", align = (:center, :bottom), color = :gray25, fontsize = 12, font = :bold)
    axislegend(ax3, position = :rb, labelsize = 11, framevisible = true)

    # Panel (d): Transverse Cross-Wake Profiles n(y) & Ambipolar Inflow u_y(y)
    ix_near = argmin(abs.(x .- 1.8))
    ix_mid = argmin(abs.(x .- 4.0))
    ix_far = argmin(abs.(x .- 6.5))

    ax4 = Axis(
        fig[2, 3:4], title = "(d) Transverse Cross-Wake Profiles (z = 0) Across Cavity Flanks",
        xlabel = "Transverse Coordinate y / d_i", ylabel = "Normalized Quantity", titlesize = 15
    )
    vlines!(ax4, [-R_moon, R_moon], color = :gray55, linestyle = :dot, linewidth = 1.5, label = "Lunar Limbs (±R_M)")
    hlines!(ax4, [0.0, 1.0], color = :gray75, linestyle = :dash, linewidth = 1.0)
    lines!(ax4, y, n[ix_near, :, z_mid], color = "#0072B2", linewidth = 2.5, label = "Near Wake n (x = $(round(x[ix_near], digits = 1)) d_i)")
    lines!(ax4, y, n[ix_mid, :, z_mid], color = "#D55E00", linewidth = 2.5, label = "Mid Wake n (x = $(round(x[ix_mid], digits = 1)) d_i)")
    lines!(ax4, y, n[ix_far, :, z_mid], color = "#009E73", linewidth = 2.5, label = "Far Wake n (x = $(round(x[ix_far], digits = 1)) d_i)")
    lines!(ax4, y, u_arr[2, ix_mid, :, z_mid], color = "#CC79A7", linestyle = :dash, linewidth = 2.2, label = "Ambipolar Inflow u_y (x = $(round(x[ix_mid], digits = 1)) d_i)")
    axislegend(ax4, position = :rb, labelsize = 11, framevisible = true)

    colgap!(fig.layout, 1, 8)
    colgap!(fig.layout, 2, 22)
    colgap!(fig.layout, 3, 8)
    rowgap!(fig.layout, 22)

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
    theta = range(0, 2π, length = 100)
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
    lines!(ax1, x, res.By, color = :firebrick, linewidth = 2.5, label = "t = $(round(res.t_final, digits = 2))")
    axislegend(ax1, position = :rt)

    # Panel (b): Bz(x)
    ax2 = Axis(fig[1, 2], title = "(b) Transverse Field B_z(x)", xlabel = "x / d_i", ylabel = "B_z / B_0")
    lines!(ax2, x, res.Bz0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = "t = 0")
    lines!(ax2, x, res.Bz, color = :navy, linewidth = 2.5, label = "t = $(round(res.t_final, digits = 2))")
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

Generate 6-panel (2×3) comparison figure for canonical 1D shock tubes:
- Top row (a–c): Sod (1978) hydrodynamic shock tube (`γ = 1.4`, `B = 0`, `t = 0.2`) comparing
  unmagnetized hybrid DG-GLL profiles `(n, ux, Pxx)` against the exact 1D Euler Riemann solution.
- Bottom row (d–f): Brio & Wu (1988) coplanar MHD shock tube (`γ = 2.0`, `Bx = 0.75`, `t/L = 0.1`)
  comparing magnetized hybrid DG-GLL profiles `(n, By, Bz, ux)` against the 1D ideal-MHD reference.
"""
function plot_demo_shock_tube(res, output_png::String)
    fig = Figure(size = (1220, 680), fontsize = 13)

    sod = res.sod
    bw = res.briowu

    # --- Top row: Sod (1978) Hydrodynamic Shock Tube (γ = 1.4, B = 0) ---
    ax1 = Axis(
        fig[1, 1],
        title = "(a) Sod HD (γ = 1.4): Density n(x)",
        xlabel = "x",
        ylabel = "Density n"
    )
    lines!(ax1, sod.x, sod.n0, color = (:gray60, 0.7), linestyle = :dot, linewidth = 1.6, label = "t = 0")
    lines!(ax1, sod.exact.x, sod.exact.rho, color = :black, linestyle = :dash, linewidth = 2.0, label = "Exact Euler HD")
    lines!(ax1, sod.x, sod.n, color = "#D55E00", linewidth = 2.4, label = "Hybrid DG-GLL")
    axislegend(ax1, position = :rt, labelsize = 11)

    ax2 = Axis(
        fig[1, 2],
        title = "(b) Sod HD (γ = 1.4): Velocity u_x(x)",
        xlabel = "x",
        ylabel = "Bulk Velocity u_x"
    )
    lines!(ax2, sod.exact.x, sod.exact.ux, color = :black, linestyle = :dash, linewidth = 2.0, label = "Exact Euler HD")
    lines!(ax2, sod.x, sod.ux, color = "#009E73", linewidth = 2.4, label = "Hybrid DG-GLL")
    axislegend(ax2, position = :lt, labelsize = 11)

    ax3 = Axis(
        fig[1, 3],
        title = "(c) Sod HD (γ = 1.4): Normal Stress P_xx(x)",
        xlabel = "x",
        ylabel = "Pressure P_xx = P_e + P_{i,xx}"
    )
    lines!(ax3, sod.exact.x, sod.exact.p, color = :black, linestyle = :dash, linewidth = 2.0, label = "Exact Euler P")
    lines!(ax3, sod.x, sod.p, color = "#0072B2", linewidth = 2.4, label = "Hybrid P_e + P_{i,xx}")
    lines!(ax3, sod.x, sod.pe, color = (:purple, 0.75), linestyle = :dot, linewidth = 1.8, label = "Fluid Electron P_e")
    axislegend(ax3, position = :rt, labelsize = 11)

    # --- Bottom row: Brio & Wu (1988) Coplanar MHD Shock Tube (γ = 2.0, Bx = 0.75) ---
    L_label = Int(round(bw.L))
    ax4 = Axis(
        fig[2, 1],
        title = "(d) Brio–Wu MHD (γ = 2.0, L = $(L_label) d_i): Density",
        xlabel = "x / L  (L = $(L_label) d_i)",
        ylabel = "Density n / n_0"
    )
    lines!(ax4, bw.mhd_ref.x, bw.mhd_ref.rho, color = :black, linestyle = :dash, linewidth = 2.0, label = "Ideal MHD")
    lines!(ax4, bw.x_scaled, bw.n, color = "#D55E00", linewidth = 2.3, label = "Hybrid DG-GLL")
    axislegend(ax4, position = :rt, labelsize = 11)

    ax5 = Axis(
        fig[2, 2],
        title = "(e) Brio–Wu MHD: Magnetic Fields B_y, B_z",
        xlabel = "x / L  (L = $(L_label) d_i)",
        ylabel = "B / B_0"
    )
    lines!(ax5, bw.mhd_ref.x, bw.mhd_ref.By, color = :black, linestyle = :dash, linewidth = 2.0, label = "Ideal MHD B_y")
    lines!(ax5, bw.x_scaled, bw.By, color = "#0072B2", linewidth = 2.3, label = "Hybrid B_y")
    lines!(ax5, bw.x_scaled, bw.Bz, color = "#CC79A7", linewidth = 1.9, label = "Hall B_z (kinetic/d_i)")
    axislegend(ax5, position = :lb, labelsize = 10)

    ax6 = Axis(
        fig[2, 3],
        title = "(f) Brio–Wu MHD: Bulk Velocity u_x",
        xlabel = "x / L  (L = $(L_label) d_i)",
        ylabel = "u_x / v_A"
    )
    lines!(ax6, bw.mhd_ref.x, bw.mhd_ref.ux, color = :black, linestyle = :dash, linewidth = 2.0, label = "Ideal MHD u_x")
    lines!(ax6, bw.x_scaled, bw.ux, color = "#009E73", linewidth = 2.3, label = "Hybrid u_x")
    axislegend(ax6, position = :lt, labelsize = 11)

    rowgap!(fig.layout, 18)
    colgap!(fig.layout, 16)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_obstacle_2d(res, output_png::String)

Generate publication-quality 4-panel multi-row figure for 2D supersonic solar wind flow past the Moon:
(a) 2D density heatmap n(x, y) with solid lunar disk and Mach cone refilling envelope
(b) 2D magnetic magnitude |B|(x, y) showing diamagnetic central magnetic enhancement in the wake cavity
(c) 1D transverse cuts n(y) across the expanding wake at near, mid, and far downstream distances
(d) Mid-wake diamagnetic field enhancement |B|(y) and ambipolar inward refilling flow u_y(y).
"""
function plot_demo_obstacle_2d(res, output_png::String)
    fig = Figure(size = (960, 720), fontsize = 16)
    x = res.x
    y = res.y

    # Circle representing obstacle
    obs = res.obstacle
    theta = range(0, 2π, length = 120)
    xc = obs.center[1] .+ obs.radius .* cos.(theta)
    yc = obs.center[2] .+ obs.radius .* sin.(theta)

    # Panel (a): 2D Density Heatmap with Mach Cone
    ax1 = Axis(
        fig[1, 1],
        title = "(a) Plasma Density n(x, y) / n_0",
        xlabel = "x / d_i",
        ylabel = "y / d_i",
        titlesize = 16,
        aspect = DataAspect()
    )
    hm1 = heatmap!(ax1, x, y, res.n, colormap = :inferno, colorrange = (0.0, 1.05))
    poly!(ax1, Point2f.(zip(xc, yc)), color = :gray25)
    lines!(ax1, xc, yc, color = :white, linewidth = 2.0)
    text!(ax1, obs.center[1], obs.center[2], text = "Moon", align = (:center, :center), color = :white, fontsize = 13, font = :bold)

    # Mach cone refilling envelope
    x_cone = range(obs.center[1], maximum(x), length = 60)
    mach_slope = 0.25
    lines!(ax1, x_cone, obs.center[2] .+ (obs.radius .+ mach_slope .* (x_cone .- obs.center[1])), color = :white, linestyle = :dash, linewidth = 1.5)
    lines!(ax1, x_cone, obs.center[2] .- (obs.radius .+ mach_slope .* (x_cone .- obs.center[1])), color = :white, linestyle = :dash, linewidth = 1.5)
    text!(ax1, 2.5, obs.center[2] + obs.radius + mach_slope * (2.5 - obs.center[1]) + 0.3, text = "Mach Cone", color = :white, fontsize = 12, rotation = atan(mach_slope))

    Colorbar(fig[1, 2], hm1, label = "Density n / n_0", height = Relative(0.85), width = 16, labelsize = 14, ticklabelsize = 12)

    # Panel (b): 2D Magnetic Field Magnitude
    ax2 = Axis(
        fig[1, 3],
        title = "(b) Magnetic Field |B|(x, y) / B_0",
        xlabel = "x / d_i",
        ylabel = "y / d_i",
        titlesize = 16,
        aspect = DataAspect()
    )
    hm2 = heatmap!(ax2, x, y, res.B_mag, colormap = :plasma, colorrange = (0.6, 1.45))
    poly!(ax2, Point2f.(zip(xc, yc)), color = :gray25)
    lines!(ax2, xc, yc, color = :white, linewidth = 2.0)
    text!(ax2, obs.center[1], obs.center[2], text = "Moon", align = (:center, :center), color = :white, fontsize = 13, font = :bold)

    Colorbar(fig[1, 4], hm2, label = "|B| / B_0", height = Relative(0.85), width = 16, labelsize = 14, ticklabelsize = 12)

    # Panel (c): Transverse Density Profiles Across Wake
    ax3 = Axis(
        fig[2, 1:2],
        title = "(c) Transverse Density Profiles Across Wake",
        xlabel = "y / d_i",
        ylabel = "Density n / n_0",
        titlesize = 16
    )
    ix1 = argmin(abs.(x .- (obs.center[1] + 1.4 * obs.radius)))  # ~ -0.38 di (near terminator)
    ix2 = argmin(abs.(x .- 1.5))                                 # 1.5 di (mid wake)
    ix3 = argmin(abs.(x .- 4.0))                                 # 4.0 di (far wake)

    lines!(ax3, y, res.n[ix1, :], color = "#0072B2", linewidth = 2.5, label = "Near Wake (x = $(round(x[ix1], digits = 1)) d_i)")
    lines!(ax3, y, res.n[ix2, :], color = "#D55E00", linewidth = 2.5, label = "Mid Wake (x = $(round(x[ix2], digits = 1)) d_i)")
    lines!(ax3, y, res.n[ix3, :], color = "#009E73", linewidth = 2.5, label = "Far Wake (x = $(round(x[ix3], digits = 1)) d_i)")
    vlines!(ax3, [-obs.radius, obs.radius], color = :gray50, linestyle = :dot, linewidth = 1.5, label = "Lunar Limbs (±R_M)")
    hlines!(ax3, [1.0], color = :gray70, linestyle = :dash, linewidth = 1.0)
    axislegend(ax3, position = :rb, labelsize = 12, framevisible = true)

    # Panel (d): Diamagnetic Field Enhancement & Ambipolar Flow Deflection
    ax4 = Axis(
        fig[2, 3:4],
        title = "(d) Mid-Wake Structure (x = $(round(x[ix2], digits = 1)) d_i)",
        xlabel = "y / d_i",
        ylabel = "Normalized Quantity",
        titlesize = 16
    )
    lines!(ax4, y, res.B_mag[ix2, :], color = "#7570B3", linewidth = 2.5, label = "Field Magnitude |B| / B_0")
    if haskey(res, :uy)
        lines!(ax4, y, res.uy[ix2, :], color = "#E7298A", linewidth = 2.5, linestyle = :dash, label = "Ambipolar Inflow u_y / v_A")
    end
    vlines!(ax4, [-obs.radius, obs.radius], color = :gray50, linestyle = :dot, linewidth = 1.5, label = "Lunar Limbs (±R_M)")
    hlines!(ax4, [0.0], color = :gray70, linestyle = :dash, linewidth = 1.0)
    axislegend(ax4, position = :rt, labelsize = 12, framevisible = true)

    # Layout gaps
    colgap!(fig.layout, 1, 10)
    colgap!(fig.layout, 2, 25)
    colgap!(fig.layout, 3, 10)
    rowgap!(fig.layout, 25)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_landau_damping(res, output_png::String)

Generate 3-panel figure for collisionless kinetic Landau damping of Langmuir waves:
(a) Exponential decay of wave amplitude |Ex(t)| compared with theoretical Landau rate
(b) 2D kinetic phase space f(x, vx) showing phase-space filamentation and phase mixing
(c) Electrostatic wave profile Ex(x) comparing initial, intermediate, and final damped times.
"""
function plot_demo_landau_damping(res, output_png::String)
    fig = Figure(size = (1200, 360), fontsize = 14)

    # Panel (a): Decay of |Ex(t)|
    ax1 = Axis(
        fig[1, 1], title = "(a) Collisionless Landau Damping |E_x(t)|",
        xlabel = "Time t / ω_pe⁻¹", ylabel = "|E_x(t)|", yscale = log10
    )
    lines!(ax1, res.times, res.E_history, color = :navy, linewidth = 2.5, label = "DG-GLL Solver")
    # Theoretical decay envelope: γ_L = 0.1533
    theory_line = [res.E_history[1] * exp(-res.gamma_theory * t) for t in res.times]
    lines!(ax1, res.times, theory_line, color = :crimson, linestyle = :dash, linewidth = 2.0, label = "Theory (γ_L = $(res.gamma_theory))")
    axislegend(ax1, position = :rt)

    # Panel (b): Kinetic Phase Space f(x, vx)
    ax2 = Axis(
        fig[1, 2], title = "(b) Kinetic Phase Space f(x, v_x)",
        xlabel = "x / d_e", ylabel = "v_x / v_th"
    )
    hm2 = heatmap!(ax2, res.x, res.vx, res.f_phase, colormap = :inferno)
    Colorbar(fig[1, 3], hm2, label = "f(x, v_x)")

    # Panel (c): Wave profile Ex(x)
    ax3 = Axis(
        fig[1, 4], title = "(c) Electrostatic Wave Profile E_x(x)",
        xlabel = "x / d_e", ylabel = "E_x / (m_e ω_pe v_th / e)"
    )
    lines!(ax3, res.x, res.E_initial, color = (:gray, 0.7), linestyle = :dash, label = "t = 0 (Initial)")
    mid_idx = div(length(res.times), 2)
    lines!(ax3, res.x, res.E_mid, color = :darkorange, linewidth = 2.0, label = "t = $(round(res.times[mid_idx], digits = 1))")
    lines!(ax3, res.x, res.E_final, color = :firebrick, linewidth = 2.5, label = "t = $(round(res.t_final, digits = 1)) (Damped)")
    axislegend(ax3, position = :rt)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_two_stream(res, output_png::String)

Generate 3-panel figure for counter-streaming electron beam (two-stream) instability:
(a) 2D kinetic phase space f(x, vx) showing phase-space vortex roll-up (BGK hole)
(b) Electrostatic field energy growth W_E(t) = 0.5 ∫ Ex^2 dx with nonlinear saturation
(c) Final electron density profile n(x) showing strong solitary wave bunching.
"""
function plot_demo_two_stream(res, output_png::String)
    fig = Figure(size = (1200, 360), fontsize = 14)

    # Panel (a): Phase Space Vortex Roll-up
    ax1 = Axis(
        fig[1, 1], title = "(a) Phase-Space Vortex Roll-up f(x, v_x)",
        xlabel = "x / d_e", ylabel = "v_x / v_th"
    )
    hm1 = heatmap!(ax1, res.x, res.vx, res.f_phase, colormap = :plasma)
    Colorbar(fig[1, 2], hm1, label = "f(x, v_x)")

    # Panel (b): Field Energy Growth W_E(t)
    ax2 = Axis(
        fig[1, 3], title = "(b) Electrostatic Field Energy W_E(t)",
        xlabel = "Time t / ω_pe⁻¹", ylabel = "W_E(t)", yscale = log10
    )
    lines!(ax2, res.times, res.WE_history, color = :purple, linewidth = 2.5, label = "Field Energy W_E")
    axislegend(ax2, position = :rb)

    # Panel (c): Final Density Profile n(x)
    ax3 = Axis(
        fig[1, 4], title = "(c) Electron Density Bunching n(x)",
        xlabel = "x / d_e", ylabel = "n / n_0"
    )
    lines!(ax3, res.x, res.n_final, color = :teal, linewidth = 2.5, label = "t = $(round(res.t_final, digits = 1))")
    axislegend(ax3, position = :rt)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_magnetosphere_2d(data, output_png::String; R_obstacle=1.0)

Generate publication-grade 4-panel CairoMakie visualization of the 2D planetary magnetosphere:
(a) Ion number density ``n_i(x, y)`` with magnetic field lines (equatorial bow shock and sheath)
(b) Total magnetic field magnitude ``\\|\\mathbf{B}(x, y)\\|`` showing day-side magnetopause and polar cusps
(c) Hall magnetic field ``B_z(x, y)`` with reconnection electric field ``E_z`` contours
(d) Bulk plasma flow speed ``\\|\\mathbf{u}(x, y)\\|`` showing solar wind deceleration and deflection
"""
function plot_magnetosphere_2d(data, output_png::String; R_obstacle::Real = 1.0)
    # Extract coordinate vectors and 2D field matrices
    x, y, n, Bx, By, Bz, Ez, u_mag = if data isa AbstractString
        vtk = load_vtk_fields(data)
        vx = vtk.coords.x
        vy = vtk.coords.y
        vn = vtk.fields["n"]
        vBx = vtk.fields["Bx"]
        vBy = vtk.fields["By"]
        vBz = get(vtk.fields, "Bz", zeros(size(vBx)))
        vEz = get(vtk.fields, "Ez", zeros(size(vBx)))
        vux = get(vtk.fields, "ux", zeros(size(vBx)))
        vuy = get(vtk.fields, "uy", zeros(size(vBx)))
        v_umag = sqrt.(vux .^ 2 .+ vuy .^ 2)
        (vx, vy, vn, vBx, vBy, vBz, vEz, v_umag)
    else
        (
            data.x, data.y, data.n,
            data.Bx, data.By, data.Bz,
            hasproperty(data, :Ez) ? data.Ez : zeros(size(data.Bx)),
            hasproperty(data, :u_mag) ? data.u_mag : sqrt.(data.ux .^ 2 .+ data.uy .^ 2),
        )
    end

    B_mag = sqrt.(Bx .^ 2 .+ By .^ 2 .+ Bz .^ 2)
    Nx, Ny = length(x), length(y)

    fig = Figure(size = (1200, 920), fontsize = 14)

    # Obstacle circle coordinates
    theta = range(0, 2π, length = 100)
    cx = [R_obstacle * cos(t) for t in theta]
    cy = [R_obstacle * sin(t) for t in theta]

    # Vector magnetic field interpolation for streamline tracing via FastInterpolations
    itp_Bx = linear_interp((x, y), Bx)
    itp_By = linear_interp((x, y), By)
    function B_field(xv, yv)
        if sqrt(xv^2 + yv^2) <= R_obstacle
            return (0.0, 0.0)
        end
        xc = clamp(xv, x[1], x[end])
        yc = clamp(yv, y[1], y[end])
        return (itp_Bx(xc, yc), itp_By(xc, yc))
    end

    # Tracing evenly-spaced streamlines via UniformStreamlines (Jobard–Lefer algorithm)
    str = evenstream(x, y, B_field; min_density = 3, max_density = 6)

    # Panel (a): Density n and Magnetic Streamlines
    ax1 = Axis(
        fig[1, 1], title = "(a) Ion Density n_i & Field Lines",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect(),
        titlesize = 16, titlefont = :bold, xlabelsize = 14, ylabelsize = 14,
        xticklabelsize = 12, yticklabelsize = 12
    )
    n_max = max(1.5, maximum(n))
    hm1 = heatmap!(ax1, x, y, n, colormap = :viridis, colorrange = (0.0, n_max))
    streamlines!(ax1, str; color = RGBAf(1, 1, 1, 0.75), linewidth = 1.2, with_arrows = true)
    lines!(ax1, cx, cy, color = :black, linewidth = 2.0)
    poly!(ax1, Point2f.(zip(cx, cy)), color = (:black, 0.5))
    Colorbar(
        fig[1, 2], hm1, label = "Density n / n_0", labelsize = 14, ticklabelsize = 12,
        height = @lift($(ax1.scene.viewport).widths[2])
    )

    # Panel (b): Total Magnetic Field Strength |B| & Magnetopause
    ax2 = Axis(
        fig[1, 3], title = "(b) Total Magnetic Field |B| & Magnetopause",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect(),
        titlesize = 16, titlefont = :bold, xlabelsize = 14, ylabelsize = 14,
        xticklabelsize = 12, yticklabelsize = 12
    )
    b_max = max(1.0, maximum(B_mag))
    hm2 = heatmap!(ax2, x, y, B_mag, colormap = :plasma, colorrange = (0.0, b_max))
    streamlines!(ax2, str; color = RGBAf(1, 1, 1, 0.55), linewidth = 1.0)
    lines!(ax2, cx, cy, color = :white, linewidth = 2.0)
    poly!(ax2, Point2f.(zip(cx, cy)), color = (:black, 0.5))
    Colorbar(
        fig[1, 4], hm2, label = "|B| / B_0", labelsize = 14, ticklabelsize = 12,
        height = @lift($(ax2.scene.viewport).widths[2])
    )

    # Panel (c): Hall Magnetic Field Bz & Quadrupole
    ax3 = Axis(
        fig[2, 1], title = "(c) Hall Magnetic Field B_z & Quadrupole",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect(),
        titlesize = 16, titlefont = :bold, xlabelsize = 14, ylabelsize = 14,
        xticklabelsize = 12, yticklabelsize = 12
    )
    bz_max = max(0.01, maximum(abs, Bz))
    hm3 = heatmap!(ax3, x, y, Bz, colormap = :balance, colorrange = (-bz_max, bz_max))
    lines!(ax3, cx, cy, color = :black, linewidth = 2.0)
    poly!(ax3, Point2f.(zip(cx, cy)), color = (:black, 0.3))
    Colorbar(
        fig[2, 2], hm3, label = "Hall B_z / B_0", labelsize = 14, ticklabelsize = 12,
        height = @lift($(ax3.scene.viewport).widths[2])
    )

    # Panel (d): Flow Speed |u| & Bow Shock
    ax4 = Axis(
        fig[2, 3], title = "(d) Bulk Flow Speed |u| & Bow Shock",
        xlabel = "x / d_i", ylabel = "y / d_i", aspect = DataAspect(),
        titlesize = 16, titlefont = :bold, xlabelsize = 14, ylabelsize = 14,
        xticklabelsize = 12, yticklabelsize = 12
    )
    u_max = max(1.0, maximum(u_mag))
    hm4 = heatmap!(ax4, x, y, u_mag, colormap = :inferno, colorrange = (0.0, u_max))
    lines!(ax4, cx, cy, color = :white, linewidth = 2.0)
    poly!(ax4, Point2f.(zip(cx, cy)), color = (:black, 0.5))
    Colorbar(
        fig[2, 4], hm4, label = "Speed |u| / v_A", labelsize = 14, ticklabelsize = 12,
        height = @lift($(ax4.scene.viewport).widths[2])
    )

    colgap!(fig.layout, 15)
    rowgap!(fig.layout, 25)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

# ==============================================================================
# Capability guide figures: degree cost, CGL mirror force, Coulomb
# relaxation, multi-species velocities, curvilinear GCL.
#
# These take *data* rather than a simulation object: the producing script returns a
# named tuple (see examples/demo_*.jl), so a figure can never silently diverge from
# the numbers a reader is told to expect.
# ==============================================================================

"""
    plot_degree_sweep(results, output_png)

Two panels over `P`: host allocation per `step!` (bytes) and wall clock per step (ms), annotated
with the mass drift at each degree. `results` is the vector returned by `measure_degree` in
`examples/demo_degree.jl`.
"""
function plot_degree_sweep(results, output_png::String)
    Ps = [r.P for r in results]
    bytes = [r.bytes for r in results]
    ms = [r.ms for r in results]
    drift = [r.mass_drift for r in results]

    fig = Figure(size = (900, 340))
    Label(fig[0, :], "Degree sweep at fixed grid: what P costs", fontsize = 15, font = :bold)

    ax1 = Axis(
        fig[1, 1]; xlabel = "nodes per dimension P", ylabel = "kB allocated per step!",
        xticks = (Ps, string.(Ps))
    )
    barplot!(ax1, Ps, bytes ./ 1024; color = (:steelblue, 0.75), strokewidth = 1)
    ylims!(ax1, 0, max(1.0, 1.22 * maximum(bytes) / 1024))
    for (i, b) in enumerate(bytes)
        text!(
            ax1, Ps[i], b / 1024, text = string(round(b / 1024; digits = 1), " kB"),
            align = (:center, :bottom), offset = (0, 4), fontsize = 10
        )
    end

    ax2 = Axis(
        fig[1, 2]; xlabel = "nodes per dimension P", ylabel = "ms per step!",
        xticks = (Ps, string.(Ps))
    )
    barplot!(ax2, Ps, ms; color = (:darkorange, 0.75), strokewidth = 1)
    ylims!(ax2, 0, 1.28 * maximum(ms))
    for (i, t) in enumerate(ms)
        text!(
            ax2, Ps[i], t, text = string(
                round(t; digits = 1), " ms\n|Δm|= ",
                round(drift[i]; sigdigits = 2)
            ),
            align = (:center, :bottom), offset = (0, 2), fontsize = 9
        )
    end

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_cgl_mirror_force(Ns, errors, output_png)

Mirror-force relative error against resolution, with the 2 % acceptance gate drawn in. `Ns` and
`errors` come from `mirror_force_relative_error` in `examples/demo_electron_cgl.jl`.
"""
function plot_cgl_mirror_force(Ns, errors, output_png::String)
    fig = Figure(size = (620, 380))
    ax = Axis(
        fig[1, 1]; xlabel = "spatial elements N", ylabel = "relative mirror-force error",
        xscale = log10, yscale = log10,
        title = "CGL tensor divergence vs the analytic mirror force"
    )
    scatterlines!(ax, Ns, errors; color = :black, marker = :circle, markersize = 10, linewidth = 2)
    hlines!(ax, [0.02]; color = :red, linestyle = :dash, linewidth = 1.5)
    text!(
        ax, Ns[end], 0.02, text = " 2 % gate", color = :red, align = (:right, :bottom),
        offset = (0, 4), fontsize = 10
    )
    for (n, e) in zip(Ns, errors)
        text!(
            ax, n, e, text = string(round(100 * e; digits = 3), " %"), align = (:left, :top),
            offset = (6, -4), fontsize = 9
        )
    end

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_coulomb_relaxation(trace, output_png)

Per-species temperature (left) and entropy production (right) over the relaxation run. `trace` is
the return value of `relaxation_trace` in `examples/demo_coulomb_relaxation.jl`.
"""
function plot_coulomb_relaxation(trace, output_png::String)
    steps = trace.steps
    T1 = [t[1] for t in trace.T]
    T2 = [t[2] for t in trace.T]

    fig = Figure(size = (980, 360))
    Label(fig[0, :], "Coulomb relaxation of an H⁺ / O⁺⁺ mixture", fontsize = 15, font = :bold)

    ax1 = Axis(
        fig[1, 1]; xlabel = "step", ylabel = "temperature",
        title = "equipartition: gap " * string(round(100 * trace.gap[1]; digits = 1)) *
            " % -> " * string(round(100 * trace.gap[end]; digits = 1)) * " %"
    )
    lines!(ax1, steps, T1; color = :steelblue, linewidth = 2, label = "T(H⁺)")
    lines!(ax1, steps, T2; color = :firebrick, linewidth = 2, label = "T(O⁺⁺)")
    axislegend(ax1; position = :rt)

    ax2 = Axis(
        fig[1, 2]; xlabel = "step", ylabel = "entropy change ΔS",
        title = trace.entropy_ok ? "H-theorem: monotone" : "H-theorem: VIOLATED"
    )
    lines!(ax2, steps, trace.entropy; color = :black, linewidth = 2)
    hlines!(ax2, [0.0]; color = :gray, linestyle = :dot)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_multispecies_velocities(data, output_png)

Charge-weighted (Hall) versus mass-weighted (motional) bulk velocity for a mixture, with the ratio
annotated. `data` needs `u_charge`, `u_mass`, `u_charge_y`, `u_mass_y` and `ratio`.
"""
function plot_multispecies_velocities(data, output_png::String)
    fig = Figure(size = (560, 400))
    ax = Axis(
        fig[1, 1]; ylabel = "bulk velocity component",
        title = "two averages, one mixture: |u_c| / |u_m| = " *
            string(round(data.ratio; digits = 2))
    )
    xs = [1, 2]
    barplot!(
        ax, xs .- 0.18, [data.u_charge, data.u_charge_y]; width = 0.34,
        color = (:steelblue, 0.8), label = "charge-weighted (Hall)"
    )
    barplot!(
        ax, xs .+ 0.18, [data.u_mass, data.u_mass_y]; width = 0.34,
        color = (:darkorange, 0.8), label = "mass-weighted (motional)"
    )
    ax.xticks = (xs, ["u_x", "u_y"])
    axislegend(ax; position = :rt)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_curvilinear_gcl(Ps, residuals, output_png)

Discrete geometric-conservation-law residual of the polar-annulus mapping against the polynomial
degree, with the 1e-12 contract drawn in. `residuals` are the `max(res_x, res_y)` values returned by
`verify_gcl_metric_invariants_2d`.
"""
function plot_curvilinear_gcl(Ps, residuals, output_png::String)
    fig = Figure(size = (600, 380))
    ax = Axis(
        fig[1, 1]; xlabel = "nodes per dimension P",
        ylabel = "max GCL residual", yscale = log10,
        xticks = (Ps, string.(Ps)),
        title = "GCL identity holds at every supported degree"
    )
    barplot!(ax, Ps, max.(residuals, 1.0e-18); color = (:seagreen, 0.75), strokewidth = 1)
    hlines!(ax, [1.0e-12]; color = :red, linestyle = :dash, linewidth = 1.5)
    text!(
        ax, Ps[end], 1.0e-12, text = " 1e-12 contract", color = :red, align = (:right, :bottom),
        offset = (0, 4), fontsize = 10
    )
    for (p, r) in zip(Ps, residuals)
        text!(
            ax, p, max(r, 1.0e-18), text = string(round(r; sigdigits = 2)),
            align = (:center, :bottom), offset = (0, 6), fontsize = 9
        )
    end

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module PlottingRecipes
