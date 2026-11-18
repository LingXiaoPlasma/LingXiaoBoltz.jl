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
    fig = Figure(size = (1000, 600), fontsize = 14)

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

    # (b) L2 norm and the two envelope rates, anchored at the first standing-wave peak.
    ax2 = Axis(
        fig[2, 1], title = "(b) Relative density perturbation ‖δn/n₀‖₂ (standing-wave Landau damping)",
        xlabel = "Time t [Ω_ci⁻¹]", ylabel = "‖δn/n₀‖₂", yscale = log10
    )
    ylims!(ax2, 1.5e-5, 3.0e-2)
    lines!(
        ax2, res.times, max.(res.l2, 1.0e-6), color = :navy, linewidth = 2.0,
        label = "LingXiaoDG ‖δn/n₀‖₂"
    )
    if hasproperty(res, :peak_times) && !isempty(res.peak_times)
        scatter!(
            ax2, res.peak_times, res.peak_l2, color = :navy, markersize = 8,
            label = "envelope peaks (ω_r ≈ $(round(res.omega_fit, digits = 3)))"
        )
        t0 = res.peak_times[1]
        a0 = res.peak_l2[1]
        tt = range(0.0, res.times[end], length = 200)
        lines!(
            ax2, tt, res.A_fit .* exp.(res.gamma_fit .* tt),
            color = :seagreen, linestyle = :dash, linewidth = 2.0,
            label = "envelope fit: γ = $(round(res.gamma_fit, digits = 4))"
        )
        lines!(
            ax2, tt, a0 .* exp.(res.gamma_ref .* (tt .- t0)),
            color = :crimson, linestyle = :dot, linewidth = 2.2,
            label = "FLEKS/Hybrid-VPIC: γ = $(res.gamma_ref)"
        )
    end
    axislegend(ax2, position = :rt, framevisible = true)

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
    _linear_overlay!(ax, t, y, gamma; label)

Exponential through the first sample, drawn only while it stays below three times the data
peak. Past saturation the linear-theory line would otherwise set the axis limits and squash
the saturated data into a corner.
"""
function _linear_overlay!(ax, t, y, gamma; label = "")
    theory = y[1] .* exp.(gamma .* t)
    cap = 3 * maximum(y)
    idx = findall(<=(cap), theory)
    isempty(idx) && return nothing
    mask = t .<= t[idx[end]]
    lines!(
        ax, t[mask], theory[mask],
        color = :black, linestyle = :dash, linewidth = 1.8, label = label
    )
    return nothing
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
    lines!(ax2, res.t, res.dU, color = :navy, linewidth = 2.2, label = "LingXiaoDG")
    _linear_overlay!(ax2, res.t, res.dU, res.gamma_ref; label = "linear theory: γ = $(res.gamma_ref)")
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
        ax3, [1.8], color = :gray, linestyle = :dash, linewidth = 1.2,
        label = "marginal 1.80 (PlasmaBO)"
    )
    axislegend(ax3, position = :lb, framevisible = true)

    # (d) transverse magnetic field.
    ax4 = Axis(
        fig[2, 3], title = "(d) Transverse magnetic field |δB⊥|",
        xlabel = "t [Ω_ci⁻¹]", ylabel = "|δB⊥| / B₀", yscale = log10
    )
    lines!(ax4, res.t, res.dB, color = :seagreen, linewidth = 2.2, label = "LingXiaoDG")
    _linear_overlay!(ax4, res.t, res.dB, res.gamma_ref; label = "linear theory: γ = $(res.gamma_ref)")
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
