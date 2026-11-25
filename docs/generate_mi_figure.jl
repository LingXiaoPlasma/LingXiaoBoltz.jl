# docs/generate_mi_figure.jl — generate the 3D3V M-I coupling figure for the docs.
#
# Uses the memory-light demo in `examples/demo_ionosphere_coupling.jl` (~12 MiB RAM)
# and merges `fig_ionosphere_coupling` into `docs/figures.toml` via `figure_manifest.jl`.
#
# Run: julia --project=docs/ docs/generate_mi_figure.jl

using LingXiaoBoltz
using CairoMakie

include(joinpath(@__DIR__, "figure_manifest.jl"))

module DemoIonosphere
    include(joinpath(@__DIR__, "..", "examples", "demo_ionosphere_coupling.jl"))
end

function plot_ionosphere_coupling(res, outpath::AbstractString)
    coupler = res.coupler
    nt, np = coupler.n_theta, coupler.n_phi
    dth = coupler.theta_max / nt
    dph = 2 * pi / np

    # Plot northern polar dial down to 50° magnetic latitude (colatitude θ_I ∈ [0°, 40°]),
    # matching standard BATS-R-US / RIM polar dial convention, and close the pole (α = 0)
    # so there is no white hole at the center.
    th_dial_max = deg2rad(40.0)
    alphas_all = [(i - 0.5) * dth for i in 1:nt]
    i_max = something(findlast(a -> a <= th_dial_max, alphas_all), nt)
    phis = vcat([(j - 1) * dph for j in 1:np], [2 * pi])
    nr = i_max + 1

    X = zeros(Float64, nr, np + 1)
    Y = zeros(Float64, nr, np + 1)
    Jpar_plot = zeros(Float64, nr, np + 1)
    Phi_plot = zeros(Float64, nr, np + 1)

    j_pole = sum(@view coupler.Jpar_N[1, :]) / np
    p_pole = sum(@view coupler.Phi_N[1, :]) / np

    for j in 1:(np + 1)
        j_src = j <= np ? j : 1
        ph = phis[j]
        cp, sp = cos(ph), sin(ph)
        X[1, j] = 0.0
        Y[1, j] = 0.0
        Jpar_plot[1, j] = j_pole
        Phi_plot[1, j] = p_pole
        for ii in 1:i_max
            rr = alphas_all[ii] / th_dial_max
            X[ii + 1, j] = rr * cp
            Y[ii + 1, j] = rr * sp
            Jpar_plot[ii + 1, j] = coupler.Jpar_N[ii, j_src]
            Phi_plot[ii + 1, j] = coupler.Phi_N[ii, j_src]
        end
    end

    fig = Figure(; size = (1180, 920), fontsize = 17)
    set2 = Makie.to_colormap(:Set2_8)

    # Helper for BATS-R-US / RIM-style polar dial guides (80°, 70°, 60°, 50° MLAT)
    function add_polar_guides!(ax)
        th_ring = range(0, 2 * pi; length = 200)
        for mlat in (80, 70, 60, 50)
            frac = (90 - mlat) / 40.0
            lines!(
                ax, frac .* cos.(th_ring), frac .* sin.(th_ring);
                color = (:gray35, mlat == 50 ? 0.95 : 0.45),
                linestyle = mlat == 50 ? :solid : :dash, linewidth = mlat == 50 ? 1.4 : 0.9
            )
            if mlat in (80, 70, 60)
                text!(
                    ax, frac * cos(deg2rad(45.0)) + 0.02, frac * sin(deg2rad(45.0)) + 0.02;
                    text = "$(mlat)°", fontsize = 11, color = :gray25
                )
            end
        end
        lines!(ax, [-1.0, 1.0], [0.0, 0.0]; color = (:gray45, 0.4), linestyle = :dot, linewidth = 0.9)
        lines!(ax, [0.0, 0.0], [-1.0, 1.0]; color = (:gray45, 0.4), linestyle = :dot, linewidth = 0.9)
        text!(ax, -1.07, 0.0; text = "Noon\n(Sun)", align = (:right, :center), fontsize = 14, color = :gray20)
        text!(ax, 1.07, 0.0; text = "Midnight", align = (:left, :center), fontsize = 14, color = :gray20)
        text!(ax, 0.0, 1.06; text = "Dusk (+y)", align = (:center, :bottom), fontsize = 14, color = :gray20)
        text!(ax, 0.0, -1.06; text = "Dawn (-y)", align = (:center, :top), fontsize = 14, color = :gray20)
        xlims!(ax, -1.58, 1.58)
        ylims!(ax, -1.28, 1.28)
        hidedecorations!(ax)
        return hidespines!(ax)
    end

    # (a) Northern Polar Dial: Mapped Field-Aligned Current J_∥,I
    ax1 = Axis(fig[1, 1]; title = L"(a) Northern Ionosphere FAC $J_{\parallel,I}$ (Region 1 / 2)", aspect = DataAspect())
    jlim = max(maximum(abs, Jpar_plot), 1.0e-6)
    hm1 = surface!(
        ax1, X, Y, zeros(size(X)); color = Jpar_plot, colormap = Reverse(:RdBu),
        colorrange = (-jlim, jlim), shading = NoShading
    )
    add_polar_guides!(ax1)
    Colorbar(fig[1, 2], hm1; label = L"$J_{\parallel,I}$ (downward $> 0$)")

    # (b) Northern Polar Dial: Ionospheric Potential Φ
    ax2 = Axis(fig[1, 3]; title = L"(b) Northern Ionosphere Potential $\Phi$ (Convection)", aspect = DataAspect())
    plim = max(maximum(abs, Phi_plot), 1.0e-6)
    hm2 = surface!(
        ax2, X, Y, zeros(size(X)); color = Phi_plot, colormap = Reverse(:RdBu),
        colorrange = (-plim, plim), shading = NoShading
    )
    add_polar_guides!(ax2)
    Colorbar(fig[1, 4], hm2; label = L"$\Phi$ (normalized)")

    # (c) Conductance Sweep: 1 / Σ_P scaling of CPCP and max|E_IB|
    ax3 = Axis(
        fig[2, 1:2];
        title = L"(c) Conductance Scaling: CPCP & $\max|E_{\mathrm{IB}}|$ vs. $\Sigma_P$",
        xlabel = L"Pedersen Conductance $\Sigma_P$",
        ylabel = "Amplitude (normalized)",
        xscale = log10, yscale = log10
    )
    sigmas = [2.0, 10.0, 50.0]
    cpcp_sweep = [res.sweep[i].cpcp_north for i in 1:3]
    e_sweep = [res.sweep[i].max_E_ib for i in 1:3]
    ref_line = cpcp_sweep[1] .* (sigmas[1] ./ sigmas)

    scatterlines!(ax3, sigmas, cpcp_sweep; color = set2[1], linewidth = 2.4, markersize = 10, label = "CPCP (North)")
    scatterlines!(ax3, sigmas, e_sweep; color = set2[2], linewidth = 2.4, markersize = 10, marker = :rect, label = L"$\max|E_{\mathrm{IB}}|$")
    lines!(ax3, sigmas, ref_line; color = :black, linestyle = :dash, linewidth = 1.4, label = L"$\propto \Sigma_P^{-1}$ reference")
    axislegend(ax3; position = :rt, framevisible = true, backgroundcolor = (:white, 0.78))

    # (d) Coupled 3D3V Time Evolution
    ax4 = Axis(
        fig[2, 3:4];
        title = "(d) Coupled 3D3V Evolution (Solar EUV + Corotation)",
        xlabel = L"Time $t$ ($\Omega_{ci}^{-1}$)",
        ylabel = "Cross-Polar-Cap Potential (CPCP)"
    )
    n_steps = length(res.cpcp_history)
    dt = res.sim.t / max(1, n_steps)
    ts = [s * dt for s in 1:n_steps]
    scatterlines!(ax4, ts, res.cpcp_history; color = set2[3], linewidth = 2.4, markersize = 9, label = "CPCP (North)")
    axislegend(ax4; position = :rt, framevisible = true, backgroundcolor = (:white, 0.78))

    mkpath(dirname(outpath))
    save(outpath, fig; px_per_unit = 2)
    return outpath
end

mkpath(FIGURES_DIR)
out = joinpath(FIGURES_DIR, "fig_ionosphere_coupling.png")
res = DemoIonosphere.run_demo_ionosphere_coupling(; n_steps = 6, dt = 0.005, verbose = true)
plot_ionosphere_coupling(res, out)

figures = Dict{String, Any}()
record_figure!(
    figures,
    "fig_ionosphere_coupling",
    ["examples/demo_ionosphere_coupling.jl", "docs/generate_mi_figure.jl"],
    "run_demo_ionosphere_coupling(n_steps = 6, dt = 0.005)"
)
write_manifest!(figures; generated_by = "docs/generate_mi_figure.jl")
println("✓ Saved ", relpath(out, REPO_ROOT))
