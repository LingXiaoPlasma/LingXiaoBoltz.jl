# docs/generate_mi_figure.jl — generate the 3D3V M-I coupling figure for the docs.
#
# Uses the memory-light demo in `examples/demo_ionosphere_coupling.jl` (~12 MiB RAM)
# and merges `fig_ionosphere_coupling` into `docs/figures.toml` via `figure_manifest.jl`.
#
# Run: julia --project=docs/ docs/generate_mi_figure.jl

using LingXiaoBoltz
using CairoMakie
using StaticArrays

include(joinpath(@__DIR__, "figure_manifest.jl"))

module DemoIonosphere
    include(joinpath(@__DIR__, "..", "examples", "demo_ionosphere_coupling.jl"))
end

function plot_ionosphere_coupling(res, outpath::AbstractString)
    coupler = res.coupler
    sol = coupler.solver
    np = sol.n_phi
    dph = sol.dphi

    # Standard MLT polar dial down to 50° magnetic latitude (colatitude theta <= 40°):
    # Noon (sunward -x, phi = pi) at Top (+Y), Midnight (+x, phi = 0) at Bottom (-Y),
    # Dawn (+y, phi = pi/2, 06 MLT) on Right (+X), Dusk (-y, phi = 3pi/2, 18 MLT) on Left (-X).
    th_dial_max = deg2rad(40.0)
    i_max = something(findlast(t -> t <= th_dial_max, sol.theta[1:(sol.n_theta_hem - 1)]), sol.i_max_N)
    phis = vcat([(j - 1) * dph for j in 1:np], [2 * pi])
    nr = i_max

    X = zeros(Float64, nr, np + 1)
    Y = zeros(Float64, nr, np + 1)
    Jr_out_plot = zeros(Float64, nr, np + 1)
    Phi_plot = zeros(Float64, nr, np + 1)

    for j in 1:(np + 1)
        j_src = j <= np ? j : 1
        ph = phis[j]
        sp_dial = sin(ph)
        cp_dial = -cos(ph)
        for ii in 1:i_max
            rr = sol.theta[ii] / th_dial_max
            X[ii, j] = rr * sp_dial
            Y[ii, j] = rr * cp_dial
            # Plot outward radial FAC = +jr_outward (+up red / -down blue, matching FLEKS)
            Jr_out_plot[ii, j] = sol.jr_outward[ii, j_src]
            Phi_plot[ii, j] = sol.phi_solved[ii, j_src]
        end
    end

    # Compute normalized E x B flow vectors in the dial plane at colatitude rings for quiver overlay
    view_f = ionosphere_field_view(sol)
    qx = Float64[]
    qy = Float64[]
    qu = Float64[]
    qv = Float64[]
    r_eval = coupler.solver.frame.r_iono
    frame = sol.frame
    rot_T = transpose(frame.rot)
    for th_deg in (8.0, 18.0, 28.0)
        th = deg2rad(th_deg)
        rr = th / th_dial_max
        for k in 0:7
            ph = k * (2 * pi / 8)
            x_smg = SVector{3, Float64}(r_eval * sin(th) * cos(ph), r_eval * sin(th) * sin(ph), r_eval * cos(th))
            x_sim = frame.center + rot_T * x_smg
            b0 = dipole_B0(frame, x_sim)
            u_sim = eval_ionosphere_u_exb(view_f, x_sim, b0; u_max = 10.0)
            u_smg = frame.rot * u_sim
            # Dial coords: X_dial = +y_smg, Y_dial = -x_smg
            push!(qx, rr * sin(ph))
            push!(qy, -rr * cos(ph))
            push!(qu, u_smg[2])
            push!(qv, -u_smg[1])
        end
    end
    u_ref = max(maximum(hypot.(qu, qv)), 1.0e-12)
    qu .*= 0.14 / u_ref
    qv .*= 0.14 / u_ref

    fig = Figure(; size = (1180, 920), fontsize = 17)
    set2 = Makie.to_colormap(:Set2_8)

    function add_polar_guides!(ax)
        th_ring = range(0, 2 * pi; length = 200)
        for mlat in (80, 70, 60, 50)
            frac = (90 - mlat) / 40.0
            lines!(
                ax, frac .* cos.(th_ring), frac .* sin.(th_ring);
                color = (:gray35, mlat == 50 ? 0.95 : 0.45),
                linestyle = mlat == 50 ? :solid : :dash, linewidth = mlat == 50 ? 1.4 : 0.9,
            )
            if mlat in (80, 70, 60)
                text!(
                    ax, frac * cos(deg2rad(45.0)) + 0.02, frac * sin(deg2rad(45.0)) + 0.02;
                    text = "$(mlat)°", fontsize = 11, color = :gray25,
                )
            end
        end
        lines!(ax, [-1.0, 1.0], [0.0, 0.0]; color = (:gray45, 0.4), linestyle = :dot, linewidth = 0.9)
        lines!(ax, [0.0, 0.0], [-1.0, 1.0]; color = (:gray45, 0.4), linestyle = :dot, linewidth = 0.9)
        text!(ax, 0.0, 1.06; text = "Noon\n(12 MLT)", align = (:center, :bottom), fontsize = 14, color = :gray20)
        text!(ax, 0.0, -1.06; text = "Midnight\n(00)", align = (:center, :top), fontsize = 14, color = :gray20)
        text!(ax, 1.07, 0.0; text = "Dawn\n(+y, 06)", align = (:left, :center), fontsize = 14, color = :gray20)
        text!(ax, -1.07, 0.0; text = "Dusk\n(-y, 18)", align = (:right, :center), fontsize = 14, color = :gray20)
        xlims!(ax, -1.58, 1.58)
        ylims!(ax, -1.32, 1.32)
        hidedecorations!(ax)
        return hidespines!(ax)
    end

    # (a) Northern Polar Dial: Outward Field-Aligned Current (+up / -down)
    ax1 = Axis(fig[1, 1]; title = L"(a) Northern Ionosphere FAC ($J_r$, $+$up / $-$down)", aspect = DataAspect())
    jlim = max(maximum(abs, Jr_out_plot), 1.0e-6)
    hm1 = surface!(
        ax1, X, Y, zeros(size(X)); color = Jr_out_plot, colormap = Reverse(:RdBu),
        colorrange = (-jlim, jlim), shading = NoShading,
    )
    add_polar_guides!(ax1)
    Colorbar(fig[1, 2], hm1; label = L"$J_r^{\text{outward}}$ ($+$up / $-$down)")

    # (b) Northern Polar Dial: Ionospheric Potential Phi + ExB Convection Vectors
    ax2 = Axis(fig[1, 3]; title = L"(b) Northern Potential $\Phi$ & $\mathbf{E}\times\mathbf{B}_0$", aspect = DataAspect())
    plim = max(maximum(abs, Phi_plot), 1.0e-6)
    hm2 = surface!(
        ax2, X, Y, zeros(size(X)); color = Phi_plot, colormap = Reverse(:RdBu),
        colorrange = (-plim, plim), shading = NoShading,
    )
    arrows!(ax2, qx, qy, qu, qv; color = (:black, 0.8), arrowsize = 9, linewidth = 1.4)
    add_polar_guides!(ax2)
    Colorbar(fig[1, 4], hm2; label = L"$\Phi$ (normalized)")

    # (c) Conductance Sweep: 1 / Sigma_P scaling of CPCP and max|E_IB|
    ax3 = Axis(
        fig[2, 1:2];
        title = L"(c) Conductance Scaling: CPCP & $\max|E_{\mathrm{IB}}|$ vs. $\Sigma_P$",
        xlabel = L"Pedersen Conductance $\Sigma_P$",
        ylabel = "Amplitude (normalized)",
        xscale = log10, yscale = log10,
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
        ylabel = "Cross-Polar-Cap Potential (CPCP)",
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
    "run_demo_ionosphere_coupling(n_steps = 6, dt = 0.005)",
)
write_manifest!(figures; generated_by = "docs/generate_mi_figure.jl")
println("✓ Saved ", relpath(out, REPO_ROOT))
