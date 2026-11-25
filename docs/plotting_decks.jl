# Plot recipes for the linear physics-deck demos (`iaw`, `pcai`).
#
# Kept in a separate module from `plotting.jl` on purpose: every existing figure in
# `docs/figures.toml` lists `docs/plotting.jl` as a source, so adding a recipe there would
# invalidate all of them. The two deck figures list *this* file and
# `docs/generate_deck_figures.jl` instead, and the eleven older entries stay valid.
module PlottingDeckRecipes

using CairoMakie
using Statistics: mean

const SET2 = Makie.to_colormap(:Set2_8)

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
        fig[1, 1], title = L"(a) Ion density perturbation $\delta n / n_0(x, t)$",
        xlabel = L"Time $t \; [\Omega_{ci}^{-1}]$", ylabel = L"x \; [d_i]",
        xlabelsize = 18, ylabelsize = 18
    )
    hm = heatmap!(
        ax1, _edges(res.t), _edges(res.x), transpose(pert),
        colormap = Reverse(:RdBu), colorrange = (-0.02, 0.02)
    )
    Colorbar(fig[1, 2], hm, label = L"\delta n / n_0", labelsize = 17)

    # (b) L2 norm and the two envelope rates, anchored at the first standing-wave peak.
    ax2 = Axis(
        fig[2, 1], title = L"(b) Relative density perturbation $\|\delta n / n_0\|_2$ (standing-wave Landau damping)",
        xlabel = L"Time $t \; [\Omega_{ci}^{-1}]$", ylabel = L"\|\delta n / n_0\|_2", yscale = log10,
        xlabelsize = 18, ylabelsize = 18
    )
    ylims!(ax2, 1.5e-5, 3.0e-2)
    lines!(
        ax2, res.times, max.(res.l2, 1.0e-6), color = SET2[3], linewidth = 2.2,
        label = L"LingXiaoBoltz $\|\delta n / n_0\|_2$"
    )
    if hasproperty(res, :peak_times) && !isempty(res.peak_times)
        scatter!(
            ax2, res.peak_times, res.peak_l2, color = SET2[3], markersize = 8,
            label = L"envelope peaks ($\omega_r \approx %$(round(res.omega_fit, digits = 3))$)"
        )
        t0 = res.peak_times[1]
        a0 = res.peak_l2[1]
        tt = range(0.0, res.times[end], length = 200)
        lines!(
            ax2, tt, res.A_fit .* exp.(res.gamma_fit .* tt),
            color = SET2[1], linestyle = :dash, linewidth = 2.2,
            label = L"envelope fit: $\gamma = %$(round(res.gamma_fit, digits = 4))$"
        )
        lines!(
            ax2, tt, a0 .* exp.(res.gamma_ref .* (tt .- t0)),
            color = SET2[2], linestyle = :dot, linewidth = 2.4,
            label = L"FLEKS/Hybrid-VPIC: $\gamma = %$(res.gamma_ref)$"
        )
    end
    axislegend(ax2, position = :rt, framevisible = true)

    fig[0, :] = Label(
        fig,
        L"Ion acoustic wave, $B = 0$: the electron pressure gradient is the only restoring force",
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
    fig = Figure(size = (1120, 860), fontsize = 17)

    # (a) u_y(x, t).
    ax1 = Axis(
        fig[1, 1], title = L"(a) Ion velocity $u_y(x, t)$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"x \; [d_i]"
    )
    uy = hcat(res.uy...)
    lim = maximum(abs, uy)
    hm = heatmap!(
        ax1, _edges(res.t), _edges(res.x), transpose(uy),
        colormap = Reverse(:RdBu), colorrange = (-lim, lim)
    )
    Colorbar(fig[1, 2], hm, label = L"u_y / v_A")

    # (b) total ion velocity magnitude.
    ax2 = Axis(
        fig[1, 3], title = L"(b) Ion velocity $|\delta U_i|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta U_i| / v_A", yscale = log10
    )
    lines!(ax2, res.t, res.dU, color = SET2[3], linewidth = 2.4, label = "LingXiaoBoltz")
    _linear_overlay!(ax2, res.t, res.dU, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax2, position = :rb, backgroundcolor = (:white, 0.78))

    # (c) pressure anisotropy.
    ax3 = Axis(
        fig[2, 1], title = "(c) Pressure anisotropy relaxation",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"P_\perp / P_\parallel"
    )
    lines!(
        ax3, res.t, res.aniso, color = SET2[2], linewidth = 2.6,
        label = L"P_\perp / P_\parallel"
    )
    hlines!(
        ax3, [3.0], color = :black, linestyle = :dot, linewidth = 1.2,
        label = "initial 3.0"
    )
    hlines!(
        ax3, [1.8], color = :gray, linestyle = :dash, linewidth = 1.2,
        label = "marginal 1.80 (PlasmaBO)"
    )
    axislegend(ax3, position = :lb, framevisible = true, backgroundcolor = (:white, 0.78))

    # (d) transverse magnetic field.
    ax4 = Axis(
        fig[2, 3], title = L"(d) Transverse magnetic field $|\delta B_\perp|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta B_\perp| / B_0", yscale = log10
    )
    lines!(ax4, res.t, res.dB, color = SET2[1], linewidth = 2.4, label = "LingXiaoBoltz")
    _linear_overlay!(ax4, res.t, res.dB, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax4, position = :rb, backgroundcolor = (:white, 0.78))

    fig[0, :] = Label(
        fig,
        L"Proton cyclotron anisotropy instability: $\beta_\parallel = 1$, $T_\perp / T_\parallel = 3$, $k d_i = 2\pi/10.5$",
        fontsize = 19, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module
