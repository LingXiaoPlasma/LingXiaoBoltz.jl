# Plot recipes for the Phase 16 physics-deck demos (`iaw`, `pcai`).
#
# Kept in a separate module from `plotting.jl` on purpose: every existing figure in
# `docs/figures.toml` lists `docs/plotting.jl` as a source, so adding a recipe there would
# invalidate all of them. The two deck figures list *this* file and
# `docs/generate_deck_figures.jl` instead, and the eleven older entries stay valid.
module PlottingDeckRecipes

using CairoMakie
using Statistics: mean

export plot_demo_iaw, plot_demo_pcai

"""
    _edges(v) -> Vector{Float64}

Cell edges for `heatmap!` from cell-centre coordinates (the GLL nodes are not uniform,
so a `range` would misplace the cells).
"""
function _edges(v)
    n = length(v)
    n >= 2 || return [v[1] - 0.5, v[1] + 0.5]
    e = Vector{Float64}(undef, n + 1)
    e[1] = v[1] - (v[2] - v[1]) / 2
    for i in 2:n
        e[i] = (v[i - 1] + v[i]) / 2
    end
    e[n + 1] = v[n] + (v[n] - v[n - 1]) / 2
    return e
end

"""
    plot_demo_iaw(res, output_png)

Two-panel ion acoustic wave figure, following the FLEKS `plotsIAW_evolution.jl` layout:
(a) space-time map of the relative density perturbation, (b) its L2 norm with the fitted
decay rate and the FLEKS/Hybrid-VPIC reference rate.
"""
function plot_demo_iaw(res, output_png::String)
    fig = Figure(size = (980, 760), fontsize = 14)

    # (a) space-time density perturbation.
    field = hcat(res.dn...)                       # (n_x, n_t)
    pert = similar(field)
    for k in axes(field, 2)
        m = mean(@view field[:, k])
        pert[:, k] .= (@view(field[:, k]) .- m) ./ m
    end
    ax1 = Axis(
        fig[1, 1], title = "(a) Ion density perturbation δn/n₀(x, t)",
        xlabel = "Time t [Ω_ci⁻¹]", ylabel = "x [dᵢ]"
    )
    hm = heatmap!(
        ax1, _edges(res.t), _edges(res.x), transpose(pert),
        colormap = :balance, colorrange = (-0.02, 0.02)
    )
    Colorbar(fig[1, 2], hm, label = "δn/n₀")

    # (b) L2 norm and the two rates, anchored at the start of the fit window.
    ax2 = Axis(
        fig[2, 1], title = "(b) Relative density perturbation ‖δn/n₀‖₂",
        xlabel = "Time t [Ω_ci⁻¹]", ylabel = "‖δn/n₀‖₂", yscale = log10
    )
    lines!(
        ax2, res.times, res.l2, color = :navy, linewidth = 2.2,
        label = "VlasovDG (DG-GLL, kinetic ions)"
    )
    t0 = 2.0
    i0 = findfirst(t -> t >= t0, res.times)
    a0 = res.l2[i0]
    tt = res.times[i0:end]
    lines!(
        ax2, tt, a0 .* exp.(res.gamma_fit .* (tt .- res.times[i0])),
        color = :seagreen, linestyle = :dash, linewidth = 2.0,
        label = "fit: γ = $(round(res.gamma_fit, digits = 4))"
    )
    lines!(
        ax2, tt, a0 .* exp.(res.gamma_ref .* (tt .- res.times[i0])),
        color = :crimson, linestyle = :dot, linewidth = 2.2,
        label = "FLEKS/Hybrid-VPIC: γ = $(res.gamma_ref)"
    )
    axislegend(ax2, position = :rb, framevisible = true)

    fig[0, :] = Label(
        fig,
        "Ion acoustic wave, B = 0: the electron pressure gradient is the only restoring force",
        fontsize = 15, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

"""
    plot_demo_pcai(res, output_png)

Four-panel proton cyclotron anisotropy instability figure, following the FLEKS
`plot_pcai.jl` layout: (a) u_y(x, t), (b) total ion velocity, (c) pressure anisotropy
relaxation, (d) transverse magnetic field, with the linear-theory growth rate overlaid.
"""
function plot_demo_pcai(res, output_png::String)
    fig = Figure(size = (1080, 820), fontsize = 14)

    # (a) u_y(x, t).
    ax1 = Axis(
        fig[1, 1], title = "(a) Ion velocity u_y(x, t)",
        xlabel = "t [Ω_ci⁻¹]", ylabel = "x [dᵢ]"
    )
    uy = hcat(res.uy...)
    lim = maximum(abs, uy)
    hm = heatmap!(
        ax1, _edges(res.t), _edges(res.x), transpose(uy),
        colormap = :balance, colorrange = (-lim, lim)
    )
    Colorbar(fig[1, 2], hm, label = "u_y / v_A")

    # (b) total ion velocity magnitude.
    ax2 = Axis(
        fig[1, 3], title = "(b) Ion velocity |δUᵢ|",
        xlabel = "t [Ω_ci⁻¹]", ylabel = "|δUᵢ| / v_A", yscale = log10
    )
    lines!(ax2, res.t, res.dU, color = :navy, linewidth = 2.2, label = "VlasovDG")
    lines!(
        ax2, res.t, res.dU[1] .* exp.(res.gamma_ref .* res.t),
        color = :black, linestyle = :dash, linewidth = 1.8,
        label = "theory: γ = $(res.gamma_ref)"
    )
    axislegend(ax2, position = :rb)

    # (c) pressure anisotropy.
    ax3 = Axis(
        fig[2, 1], title = "(c) Pressure anisotropy relaxation",
        xlabel = "t [Ω_ci⁻¹]", ylabel = "P⊥ / P∥"
    )
    lines!(
        ax3, res.t, res.aniso, color = :firebrick, linewidth = 2.4,
        label = "P⊥/P∥"
    )
    hlines!(
        ax3, [3.0], color = :black, linestyle = :dot, linewidth = 1.2,
        label = "initial 3.0"
    )
    hlines!(
        ax3, [1.0], color = :gray, linestyle = :dash, linewidth = 1.0,
        label = "isotropic"
    )
    axislegend(ax3, position = :lb)

    # (d) transverse magnetic field.
    ax4 = Axis(
        fig[2, 3], title = "(d) Transverse magnetic field |δB⊥|",
        xlabel = "t [Ω_ci⁻¹]", ylabel = "|δB⊥| / B₀", yscale = log10
    )
    lines!(ax4, res.t, res.dB, color = :seagreen, linewidth = 2.2, label = "VlasovDG")
    lines!(
        ax4, res.t, res.dB[1] .* exp.(res.gamma_ref .* res.t),
        color = :black, linestyle = :dash, linewidth = 1.8,
        label = "theory: γ = $(res.gamma_ref)"
    )
    axislegend(ax4, position = :rb)

    fig[0, :] = Label(
        fig,
        "Proton cyclotron anisotropy instability: β∥ = 1, T⊥/T∥ = 3, k dᵢ = 2π/10.5",
        fontsize = 15, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module
