# Plot recipes for the Phase 13 capability guides (degree sweep, CGL mirror force,
# Coulomb relaxation, multi-species velocities, curvilinear GCL).
#
# Kept in a separate module from `plotting.jl` on purpose (just like `plotting_decks.jl`):
# the eleven benchmark figures in `docs/figures.toml` list `docs/plotting.jl` as a source,
# so keeping capability recipes here lets `docs/generate_capability_figures.jl` update the
# five capability figures without invalidating the 2D/3D benchmark manifest entries.
module PlottingCapabilityRecipes

using CairoMakie
using LingXiaoDG

export plot_degree_sweep, plot_cgl_mirror_force, plot_coulomb_relaxation,
    plot_multispecies_velocities, plot_curvilinear_gcl

# ==============================================================================
# 1. Degree Sweep: Spectral Accuracy vs Cost & Conservation
# ==============================================================================

"""
    plot_degree_sweep(results, output_png)

Three-panel overview of what polynomial degree `P` (with `P` GLL nodes per axis, polynomial
degree `p = P - 1`) buys and what it costs on a fixed 1D3V grid:
(a) spectral derivative L² error on a fixed 4-element mesh and GLL node placement `ξ_i ∈ [-1, 1]`,
(b) wall-clock ms per `step!` alongside the `P⁴` phase-space DOF scaling,
(c) grid-independent host launch allocation (kB/step) and machine-precision mass conservation.
"""
function plot_degree_sweep(results, output_png::String)
    Ps = [r.P for r in results]
    bytes_kb = [r.bytes / 1024 for r in results]
    ms = [r.ms for r in results]
    drift = [r.mass_drift for r in results]
    l2_err = [r.l2_error for r in results]
    dofs = [r.dofs_per_step for r in results]
    xlabels = ["P = $(P)\n(p = $(P-1))" for P in Ps]

    fig = Figure(size = (1240, 460), fontsize = 13)

    # Panel (a): Spectral Accuracy (top) + GLL quadrature node distribution (bottom)
    ga = GridLayout(fig[1, 1])
    ax1 = Axis(
        ga[1, 1];
        title = "(a) Spectral Accuracy at Fixed Mesh (Nx = 4)",
        ylabel = "Relative L² Derivative Error",
        yscale = log10,
        xticks = (Ps, ["P = $P (p = $(P-1))" for P in Ps]),
        yminorgridvisible = true
    )
    ylims!(ax1, 4.0e-4, 4.5e-1)
    xlims!(ax1, 2.7, 5.3)
    scatterlines!(
        ax1, Ps, l2_err;
        color = :crimson, marker = :circle, markersize = 12, linewidth = 2.6
    )
    for (i, P) in enumerate(Ps)
        gain_str = i == 1 ? "$(round(100 * l2_err[i]; digits = 1)) %" :
            "$(round(100 * l2_err[i]; sigdigits = 2)) % ($(round(Int, l2_err[1] / l2_err[i]))×)"
        al = i == length(Ps) ? (:right, :top) : (:left, :bottom)
        off = i == length(Ps) ? (-10, -8) : (10, 6)
        text!(
            ax1, P, l2_err[i];
            text = gain_str, align = al, offset = off,
            fontsize = 11, font = :bold, color = :crimson
        )
    end

    ax1_nodes = Axis(
        ga[2, 1];
        title = "Reference Element GLL Nodes ξ_i ∈ [-1, 1]",
        xlabel = "Reference coordinate ξ",
        ylabel = "Nodes P",
        yticks = (Ps, ["P = $P" for P in Ps]),
        xticks = [-1.0, -0.5, 0.0, 0.5, 1.0],
        titlesize = 12
    )
    xlims!(ax1_nodes, -1.12, 1.12)
    ylims!(ax1_nodes, minimum(Ps) - 0.55, maximum(Ps) + 0.55)
    vlines!(ax1_nodes, [-1.0, 1.0]; color = :gray60, linestyle = :dash, linewidth = 1.2)
    for r in results
        hlines!(ax1_nodes, [r.P]; color = :gray80, linewidth = 1.5)
        scatter!(
            ax1_nodes, Vector{Float64}(r.xi), fill(Float64(r.P), length(r.xi));
            color = :navy, markersize = 10, strokecolor = :white, strokewidth = 1.5
        )
    end
    rowsize!(ga, 1, Relative(0.60))
    rowsize!(ga, 2, Relative(0.40))
    rowgap!(ga, 10)

    # Panel (b): Wall-clock ms/step vs P^4 phase-space DOF scaling
    ax2 = Axis(
        fig[1, 2];
        title = "(b) Wall-Clock Cost & 1D3V P⁴ Scaling",
        xlabel = "Polynomial degree configuration",
        ylabel = "Wall-clock time per step! [ms]",
        xticks = (Ps, xlabels)
    )
    p4_scale = [ms[2] * (P / Ps[2])^4 for P in Ps]
    ymax2 = max(maximum(ms), maximum(p4_scale))
    ylims!(ax2, 0, 1.38 * ymax2)
    xlims!(ax2, 2.45, 5.55)
    barplot!(
        ax2, Ps, ms;
        color = (:darkorange, 0.80), strokecolor = :black, strokewidth = 1.2, width = 0.52,
        label = "Measured wall-clock (ms/step)"
    )
    scatterlines!(
        ax2, Ps, p4_scale;
        color = :navy, linestyle = :dash, marker = :diamond, markersize = 10, linewidth = 2.2,
        label = "P⁴ DOF scaling (from P = 4)"
    )
    for (i, t) in enumerate(ms)
        dof_k = round(Int, dofs[i] / 1000)
        y_top = max(t, p4_scale[i])
        text!(
            ax2, Ps[i], y_top;
            text = "$(round(t; digits = 1)) ms\n($(dof_k)k DOFs)",
            align = (:center, :bottom), offset = (0, 6), fontsize = 11, font = :bold
        )
    end
    axislegend(ax2; position = :lt, labelsize = 11, framevisible = true)

    # Panel (c): Grid-independent host launch allocation & mass conservation
    ax3 = Axis(
        fig[1, 3];
        title = "(c) Host Launch Allocation & Conservation",
        xlabel = "Polynomial degree configuration",
        ylabel = "Host memory allocated per step! [kB]",
        xticks = (Ps, xlabels)
    )
    ylims!(ax3, 0, max(1.0, 1.38 * maximum(bytes_kb)))
    xlims!(ax3, 2.45, 5.55)
    barplot!(
        ax3, Ps, bytes_kb;
        color = (:steelblue, 0.80), strokecolor = :black, strokewidth = 1.2, width = 0.52,
        label = "Steady-state host allocation per step!"
    )
    for (i, kb) in enumerate(bytes_kb)
        drift_str = drift[i] < 1.0e-15 ? "|Δm/m₀| < 10⁻¹⁵" : "|Δm/m₀| = $(round(drift[i]; sigdigits = 2))"
        text!(
            ax3, Ps[i], kb;
            text = "$(round(kb; digits = 1)) kB\n$(drift_str)",
            align = (:center, :bottom), offset = (0, 6), fontsize = 11, font = :bold
        )
    end
    axislegend(ax3; position = :lt, labelsize = 10, framevisible = true)

    Label(
        fig[0, 1:3],
        "Polynomial Degree Trade-Off (1D3V): Spectral Accuracy Gain vs. P⁴ Phase-Space Cost",
        fontsize = 16, font = :bold
    )

    colsize!(fig.layout, 1, Relative(0.36))
    colsize!(fig.layout, 2, Relative(0.32))
    colsize!(fig.layout, 3, Relative(0.32))
    colgap!(fig.layout, 20)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

# ==============================================================================
# 2. CGL Mirror Force: Spatial Force Profile & Spectral Convergence
# ==============================================================================

"""
    plot_cgl_mirror_force(data, output_png)

Two-panel verification of the double-adiabatic CGL electron pressure tensor divergence:
(a) physical mirror field `|B(x)|/B₀` and parallel mirror force `b·(∇·P_e)` across `x/L`,
    comparing the exact analytic curve against discrete DG-GLL nodal values,
(b) mesh-refinement convergence of the relative L² error across `N ∈ {8, 16, 32, 64}`
    against the 2 % CI acceptance gate.
"""
function plot_cgl_mirror_force(data, output_png::String)
    Ns = data.Ns
    errors = data.errors
    prof_coarse = data.prof_coarse
    prof_fine = data.prof_fine

    fig = Figure(size = (1140, 460), fontsize = 13)

    # Panel (a): Spatial profile of |B(x)| and parallel mirror force b · (∇·P_e)
    ga = GridLayout(fig[1, 1])
    ax_b = Axis(
        ga[1, 1];
        title = "(a) Magnetic Bottle Geometry & Parallel Mirror Force Profile",
        ylabel = "|B(x)| / B₀",
        xticklabelsvisible = false
    )
    x_dense = range(0.0, 1.0, length = 300)
    B0, B1, Ppar, Pperp = 1.0, 0.4, 1.0, 0.5
    k = 2π
    Bmag_dense = [sqrt(B0^2 + (B1 * cos(k * x))^2) / B0 for x in x_dense]
    ref_dense = [
        begin
            by = B1 * cos(k * x)
            B2 = B0^2 + by^2
            bx = B0 / sqrt(B2)
            dlnB = (by * (-k * B1 * sin(k * x))) / B2
            -(Ppar - Pperp) * bx * dlnB
        end for x in x_dense
    ]
    band!(ax_b, x_dense, fill(1.0, length(x_dense)), Bmag_dense; color = (:royalblue, 0.18))
    lines!(ax_b, x_dense, Bmag_dense; color = :royalblue, linewidth = 2.2, label = "|B(x)| / B₀ (B₁/B₀ = 0.4)")
    axislegend(ax_b; position = :rt, labelsize = 10, framevisible = true)

    ax_f = Axis(
        ga[2, 1];
        xlabel = "Normalized spatial coordinate x / L",
        ylabel = "Mirror force b·(∇·P_e)"
    )
    hlines!(ax_f, [0.0]; color = :gray65, linestyle = :dot, linewidth = 1.2)
    vlines!(ax_f, collect(range(0.0, 1.0, length = 9)); color = (:gray75, 0.6), linestyle = :dash, linewidth = 1.0)
    lines!(
        ax_f, x_dense, ref_dense;
        color = :black, linewidth = 2.6, label = "Analytic -(P_∥ - P_⊥) b·∇ln B"
    )
    scatter!(
        ax_f, prof_coarse.x, prof_coarse.num;
        color = (:darkorange, 0.9), marker = :utriangle, markersize = 8,
        label = "DG-GLL nodes (N = 8, err = $(round(100 * prof_coarse.rel_err; digits = 2)) %)"
    )
    scatter!(
        ax_f, prof_fine.x[1:2:end], prof_fine.num[1:2:end];
        color = :seagreen, marker = :circle, markersize = 7,
        label = "DG-GLL nodes (N = 16, err = $(round(100 * prof_fine.rel_err; digits = 2)) %)"
    )
    axislegend(ax_f; position = :rb, labelsize = 10, framevisible = true)
    rowsize!(ga, 1, Relative(0.35))
    rowsize!(ga, 2, Relative(0.65))
    rowgap!(ga, 6)

    # Panel (b): Convergence of relative L² error vs spatial element count N
    ax2 = Axis(
        fig[1, 2];
        title = "(b) Spectral Convergence Under Mesh Refinement (P = 4)",
        xlabel = "Spatial element count N",
        ylabel = "Relative L² mirror-force error",
        xscale = log10,
        yscale = log10,
        xticks = (Ns, ["N = $N" for N in Ns]),
        yminorgridvisible = true
    )
    xlims!(ax2, 6.2, 84.0)
    ylims!(ax2, 4.0e-5, 1.2e-1)

    # Shaded passing zone below 2% gate
    band!(ax2, [6.2, 84.0], [4.0e-5, 4.0e-5], [0.02, 0.02]; color = (:seagreen, 0.10))
    hlines!(ax2, [0.02]; color = :crimson, linestyle = :dash, linewidth = 2.0)
    text!(
        ax2, 78.0, 0.022;
        text = "2 % CI acceptance gate", color = :crimson,
        align = (:right, :bottom), fontsize = 11, font = :bold
    )

    # Reference O(N^-3) slope for first derivative of p = 3 (P = 4) basis
    ref_n3 = [errors[2] * 1.18 * (Ns[2] / Float64(n))^3 for n in Ns]
    lines!(
        ax2, Ns, ref_n3;
        color = :gray45, linestyle = :dot, linewidth = 2.0,
        label = "Reference O(N⁻³) derivative order (p = 3)"
    )

    scatterlines!(
        ax2, Ns, errors;
        color = :navy, marker = :circle, markersize = 12, linewidth = 2.6,
        label = "Discrete CGL operator error (8.0× per 2× N)"
    )

    for (i, (n, e)) in enumerate(zip(Ns, errors))
        pct_str = e >= 0.01 ? "$(round(100 * e; digits = 2)) %" : "$(round(100 * e; sigdigits = 2)) %"
        al = i == length(Ns) ? (:right, :bottom) : (:left, :bottom)
        off = i == length(Ns) ? (-10, 6) : (8, 6)
        text!(
            ax2, n, e;
            text = pct_str, align = al, offset = off,
            fontsize = 11, font = :bold, color = e < 0.02 ? :seagreen : :firebrick
        )
    end
    axislegend(ax2; position = :lb, labelsize = 10, framevisible = true)

    Label(
        fig[0, 1:2],
        "CGL Double-Adiabatic Electron Closure: Parallel Mirror Force b·(∇·P_e) = ∂_s P_∥ − (P_∥ − P_⊥) b·∇ln B",
        fontsize = 15, font = :bold
    )

    colsize!(fig.layout, 1, Relative(0.53))
    colsize!(fig.layout, 2, Relative(0.47))
    colgap!(fig.layout, 22)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

# ==============================================================================
# 3. Coulomb Relaxation: Equipartition, H-Theorem & Velocity Thermalization
# ==============================================================================

"""
    plot_coulomb_relaxation(trace, output_png)

Three-panel visualization of cross-species Fokker–Planck Coulomb relaxation:
(a) temperature relaxation `T_s(t)` toward the energy-conserving equilibrium `T_eq`
    alongside the analytical exponential relaxation curve and conserved mean temperature,
(b) monotone Boltzmann entropy production `ΔS(t) ≥ 0` (H-theorem) and thermal energy exchange,
(c) 1D marginal velocity distribution `f_s(v_x)` and kinetic redistribution `Δf_s(v_x)`.
"""
function plot_coulomb_relaxation(trace, output_png::String)
    steps = trace.steps
    T1 = [t[1] for t in trace.T]
    T2 = [t[2] for t in trace.T]
    T_eq = trace.T_eq
    n1, n2 = trace.n_ref[1], trace.n_ref[2]
    T_mean = [(n1 * t[1] + n2 * t[2]) / (n1 + n2) for t in trace.T]

    # Fit exponential equilibration rate d(T2 - T1)/dt = -ν_eq (T2 - T1) from the trace
    dT0 = T2[1] - T1[1]
    dTend = T2[end] - T1[end]
    nu_eq = -log(dTend / dT0) / steps[end]

    fig = Figure(size = (1260, 460), fontsize = 13)

    # Panel (a): Full analytical relaxation trajectory + 200-step explicit DG run
    ax1 = Axis(
        fig[1, 1];
        title = "(a) Temperature Equilibration Toward T_eq",
        xlabel = "Collision step (full equilibration horizon)",
        ylabel = "Temperature T_s = m_s θ_s"
    )
    s_horizon = range(0.0, 2200.0, length = 300)
    T1_ana = [T_eq + (T1[1] - T_eq) * exp(-nu_eq * s) for s in s_horizon]
    T2_ana = [T_eq + (T2[1] - T_eq) * exp(-nu_eq * s) for s in s_horizon]

    vspan!(ax1, 0, steps[end]; color = (:gold, 0.24))
    text!(
        ax1, steps[end] + 45, 6.85;
        text = "← 200-step CI gate\n   (gap: $(round(100 * trace.gap[1]; digits = 1))% → $(round(100 * trace.gap[end]; digits = 1))%)",
        align = (:left, :top), fontsize = 10, font = :bold, color = :gray25
    )

    lines!(
        ax1, s_horizon, T2_ana;
        color = (:firebrick, 0.55), linestyle = :dash, linewidth = 2.0,
        label = "Exponential fit: T(He²⁺)"
    )
    lines!(
        ax1, s_horizon, T1_ana;
        color = (:steelblue, 0.55), linestyle = :dash, linewidth = 2.0,
        label = "Exponential fit: T(H⁺)"
    )
    hlines!(
        ax1, [T_eq];
        color = :seagreen, linestyle = :dot, linewidth = 2.2,
        label = "Equilibrium T_eq = $(round(T_eq; digits = 2))"
    )
    lines!(
        ax1, steps, T2;
        color = :firebrick, linewidth = 3.4,
        label = "DG T(He²⁺): $(round(T2[1]; digits = 2)) → $(round(T2[end]; digits = 2))"
    )
    lines!(
        ax1, steps, T1;
        color = :steelblue, linewidth = 3.4,
        label = "DG T(H⁺): $(round(T1[1]; digits = 2)) → $(round(T1[end]; digits = 2))"
    )
    lines!(
        ax1, steps, T_mean;
        color = :seagreen, linewidth = 2.8,
        label = "Conserved ⟨T⟩"
    )
    axislegend(ax1; position = :rt, labelsize = 9.5, framevisible = true)

    # Panel (b): Entropy production ΔS(t) & Equal-and-Opposite Thermal Energy Exchange
    gb = GridLayout(fig[1, 2])
    ax2 = Axis(
        gb[1, 1];
        title = "(b) H-Theorem: Entropy ΔS(t) ≥ 0",
        ylabel = "Entropy change ΔS",
        xticklabelsvisible = false
    )
    hlines!(ax2, [0.0]; color = :gray60, linestyle = :dot, linewidth = 1.2)
    band!(ax2, steps, zeros(length(steps)), trace.entropy; color = (:purple, 0.16))
    lines!(
        ax2, steps, trace.entropy;
        color = :purple, linewidth = 2.6,
        label = trace.entropy_ok ? "ΔS(t) monotone ✓" : "VIOLATED"
    )
    axislegend(ax2; position = :rb, labelsize = 10, framevisible = true)

    ax2_e = Axis(
        gb[2, 1];
        title = "Energy Exchange Δ(3/2 n_s T_s)",
        xlabel = "Collision step (Δt = 10⁻⁴)",
        ylabel = "ΔE_s",
        titlesize = 12
    )
    dE1 = [1.5 * n1 * (t[1] - T1[1]) for t in trace.T]
    dE2 = [1.5 * n2 * (t[2] - T2[1]) for t in trace.T]
    ylims!(ax2_e, -0.45, 0.45)
    hlines!(ax2_e, [0.0]; color = :black, linestyle = :dash, linewidth = 1.6, label = "Sum ΔE_tot = 0")
    lines!(ax2_e, steps, dE1; color = :steelblue, linewidth = 2.5, label = "+ΔE(H⁺)")
    lines!(ax2_e, steps, dE2; color = :firebrick, linewidth = 2.5, label = "-ΔE(He²⁺)")
    axislegend(ax2_e; position = :lb, labelsize = 9.5, framevisible = true, nbanks = 2)
    rowsize!(gb, 1, Relative(0.50))
    rowsize!(gb, 2, Relative(0.50))
    rowgap!(gb, 10)

    # Panel (c): Velocity distribution marginals f_s(v_x) & difference Δf_s(v_x)
    gc = GridLayout(fig[1, 3])
    ax3 = Axis(
        gc[1, 1];
        title = "(c) Velocity Marginals f_s(v_x)",
        ylabel = "f_s(v_x)",
        xticklabelsvisible = false
    )
    ylims!(ax3, 0.0, 1.22 * max(maximum(trace.f1_init), maximum(trace.f2_init)))
    lines!(ax3, trace.vx, trace.f1_init; color = (:steelblue, 0.55), linestyle = :dash, linewidth = 2.0, label = "H⁺ (t = 0)")
    lines!(ax3, trace.vx, trace.f1_final; color = :steelblue, linewidth = 2.4, label = "H⁺ (step 200)")
    lines!(ax3, trace.vx, trace.f2_init; color = (:firebrick, 0.55), linestyle = :dash, linewidth = 2.0, label = "He²⁺ (t = 0)")
    lines!(ax3, trace.vx, trace.f2_final; color = :firebrick, linewidth = 2.4, label = "He²⁺ (step 200)")
    axislegend(ax3; position = :rt, labelsize = 9.5, framevisible = true)

    ax3_diff = Axis(
        gc[2, 1];
        title = "Thermalization Shift Δf_s(v_x)",
        xlabel = "Velocity v_x",
        ylabel = "f(t_end) − f(0)",
        titlesize = 12
    )
    df1 = trace.f1_final .- trace.f1_init
    df2 = trace.f2_final .- trace.f2_init
    ylims!(ax3_diff, 1.25 * min(minimum(df1), minimum(df2)), 1.35 * max(maximum(df1), maximum(df2)))
    hlines!(ax3_diff, [0.0]; color = :gray60, linestyle = :dot, linewidth = 1.2)
    lines!(ax3_diff, trace.vx, df1; color = :steelblue, linewidth = 2.2, label = "Δf(H⁺): broadens")
    lines!(ax3_diff, trace.vx, df2; color = :firebrick, linewidth = 2.2, label = "Δf(He²⁺): narrows")
    axislegend(ax3_diff; position = :rb, labelsize = 9.5, framevisible = true)
    rowsize!(gc, 1, Relative(0.50))
    rowsize!(gc, 2, Relative(0.50))
    rowgap!(gc, 10)

    Label(
        fig[0, 1:3],
        "Cross-Species Coulomb Collisions (H⁺ / He²⁺): Thermal Equipartition, Conservation & Boltzmann H-Theorem",
        fontsize = 15, font = :bold
    )

    colsize!(fig.layout, 1, Relative(0.38))
    colsize!(fig.layout, 2, Relative(0.31))
    colsize!(fig.layout, 3, Relative(0.31))
    colgap!(fig.layout, 20)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

# ==============================================================================
# 4. Multi-Species Bulk Velocities: Phase Space & Mixture Ratio Sweep
# ==============================================================================

"""
    plot_multispecies_velocities(data, output_png)

Two-panel physical explanation of why a multi-species hybrid plasma carries two distinct
bulk velocities:
(a) 1D velocity distributions of drifting light H⁺ (`m = 1, u_x = 1`) and stationary heavy
    O⁺ (`m = 16, u_x = 0`), marking where the mass-weighted motional velocity `u_m` and
    charge-weighted Hall velocity `u_c` sit on the velocity axis,
(b) parametric dependence of `u_c`, `u_m`, and their ratio `|u_c| / |u_m|` across the heavy-ion
    number fraction `n(O⁺) / n_tot`, comparing analytic curves with 3D3V GLL quadrature.
"""
function plot_multispecies_velocities(data, output_png::String)
    fig = Figure(size = (1160, 460), fontsize = 13)

    # Panel (a): Phase-space distributions f_s(v_x) + vertical velocity markers
    ax1 = Axis(
        fig[1, 1];
        title = "(a) 50/50 H⁺/O⁺ Mixture in Velocity Space & Bulk Velocity Locations",
        xlabel = "Velocity v_x / v_A",
        ylabel = "Normalized distribution f_s(v_x)"
    )
    vx_dense = range(-2.6, 3.2, length = 400)
    theta = data.theta
    f_o = [exp(-(v - data.u_o)^2 / (2 * theta)) / sqrt(2π * theta) for v in vx_dense]
    f_h = [exp(-(v - data.u_h)^2 / (2 * theta)) / sqrt(2π * theta) for v in vx_dense]

    band!(ax1, vx_dense, zeros(length(vx_dense)), f_o; color = (:darkorange, 0.22))
    lines!(
        ax1, vx_dense, f_o;
        color = :darkorange, linewidth = 2.6,
        label = "Heavy O⁺ (m = 16 m_p, Z = 1, u_x = 0.0)"
    )
    band!(ax1, vx_dense, zeros(length(vx_dense)), f_h; color = (:steelblue, 0.22))
    lines!(
        ax1, vx_dense, f_h;
        color = :steelblue, linewidth = 2.6,
        label = "Light H⁺ beam (m = 1 m_p, Z = 1, u_x = 1.0)"
    )

    # Vertical lines for the two composite velocities
    um = data.u_mass
    uc = data.u_charge
    vlines!(ax1, [um]; color = :firebrick, linewidth = 3.0, linestyle = :solid)
    vlines!(ax1, [uc]; color = :navy, linewidth = 3.0, linestyle = :dash)

    ylims!(ax1, 0.0, 0.88)
    text!(
        ax1, um - 0.08, 0.81;
        text = "u_m = $(round(um; digits = 3))\n(mass-weighted:\n -u_m × B motional)",
        align = (:right, :top), fontsize = 11, font = :bold, color = :firebrick
    )
    text!(
        ax1, uc + 0.08, 0.81;
        text = "u_c = $(round(uc; digits = 3))\n(charge-weighted:\n J × B / en_e Hall)",
        align = (:left, :top), fontsize = 11, font = :bold, color = :navy
    )
    lines!(
        ax1, [um + 0.02, uc - 0.02], [0.61, 0.61];
        color = :black, linewidth = 2.4
    )
    scatter!(
        ax1, [um + 0.03, uc - 0.03], [0.61, 0.61];
        color = :black, marker = [:ltriangle, :rtriangle], markersize = 10
    )
    text!(
        ax1, 0.5 * (um + uc), 0.63;
        text = "$(round(data.ratio; digits = 2))× difference",
        align = (:center, :bottom), fontsize = 11, font = :bold, color = :black
    )
    axislegend(ax1; position = :lt, labelsize = 10, framevisible = true)

    # Panel (b): Parametric sweep over heavy-ion fraction f_O = n_O / (n_H + n_O)
    gb = GridLayout(fig[1, 2])
    ax2 = Axis(
        gb[1, 1];
        title = "(b) Bulk Velocities Across Heavy-Ion Fraction f(O⁺) = n(O⁺) / n_tot",
        ylabel = "Bulk velocity u_x / v_A",
        xticklabelsvisible = false
    )
    fO_grid = range(0.0, 0.95, length = 200)
    uc_ana = [1.0 - fO for fO in fO_grid]
    um_ana = [(1.0 - fO) / ((1.0 - fO) + 16.0 * fO) for fO in fO_grid]

    vlines!(ax2, [0.5]; color = :gray65, linestyle = :dot, linewidth = 1.5)
    lines!(ax2, fO_grid, uc_ana; color = :navy, linestyle = :dash, linewidth = 2.2, label = "Analytic u_c = Σ Z_s n_s u_s / Σ Z_s n_s")
    lines!(ax2, fO_grid, um_ana; color = :firebrick, linestyle = :solid, linewidth = 2.2, label = "Analytic u_m = Σ m_s n_s u_s / Σ m_s n_s")
    scatter!(ax2, data.f_O_samples, data.uc_disc; color = :navy, markersize = 10, label = "3D3V DG-GLL u_c")
    scatter!(ax2, data.f_O_samples, data.um_disc; color = :firebrick, marker = :utriangle, markersize = 10, label = "3D3V DG-GLL u_m")
    axislegend(ax2; position = :rt, labelsize = 9.5, framevisible = true)

    ax2_ratio = Axis(
        gb[2, 1];
        xlabel = "Oxygen number fraction f(O⁺) = n(O⁺) / (n(H⁺) + n(O⁺))",
        ylabel = "Ratio |u_c| / |u_m|"
    )
    ratio_ana = [1.0 + 15.0 * fO for fO in fO_grid]
    vlines!(ax2_ratio, [0.5]; color = :gray65, linestyle = :dot, linewidth = 1.5)
    hlines!(ax2_ratio, [2.0]; color = :seagreen, linestyle = :dot, linewidth = 1.5, label = "2× CI separation gate")
    lines!(ax2_ratio, fO_grid, ratio_ana; color = :purple, linewidth = 2.4, label = "Analytic 1 + 15 f(O⁺) (8.5× at 50/50)")
    scatter!(ax2_ratio, data.f_O_samples, data.ratio_disc; color = :purple, markersize = 10, label = "3D3V DG-GLL (7.86× at 50/50, v ∈ [-4,4]³)")
    axislegend(ax2_ratio; position = :lt, labelsize = 9.5, framevisible = true)

    rowsize!(gb, 1, Relative(0.54))
    rowsize!(gb, 2, Relative(0.46))
    rowgap!(gb, 8)

    Label(
        fig[0, 1:2],
        "Multi-Species Ohm's Law (H⁺ + O⁺): Charge-Weighted Hall Velocity u_c vs. Mass-Weighted Motional Velocity u_m",
        fontsize = 15, font = :bold
    )

    colsize!(fig.layout, 1, Relative(0.51))
    colsize!(fig.layout, 2, Relative(0.49))
    colgap!(fig.layout, 22)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

# ==============================================================================
# 5. Curvilinear GCL: Spectral Element Meshes & Metric Invariants
# ==============================================================================

"""
    _draw_curvilinear_mesh!(ax, mapping, metric; colormap = :viridis, log_jacobian = false)

Render a 2D curvilinear spectral-element mesh colored by its metric Jacobian `J(x, y)`,
with element boundaries drawn in black and internal GLL quadrature nodes overlaid.
"""
function _draw_curvilinear_mesh!(ax, mapping, metric; colormap = :viridis, log_jacobian::Bool = false)
    P = size(metric.x, 1)
    Nx, Ny = metric.Nx, metric.Ny

    # Draw smooth sub-sampled Jacobian surface inside each element
    n_sub = 16
    xi_sub = range(-1.0, 1.0, length = n_sub)
    eta_sub = range(-1.0, 1.0, length = n_sub)

    J_vals = log_jacobian ? log10.(metric.J) : metric.J
    crange = (minimum(J_vals), maximum(J_vals))

    last_hm = nothing
    for iy in 1:Ny, ix in 1:Nx
        xs = zeros(Float64, n_sub, n_sub)
        ys = zeros(Float64, n_sub, n_sub)
        js = zeros(Float64, n_sub, n_sub)
        for j in 1:n_sub, i in 1:n_sub
            xi_g = -1.0 + (2.0 / Nx) * ((ix - 1) + 0.5 * (xi_sub[i] + 1.0))
            eta_g = -1.0 + (2.0 / Ny) * ((iy - 1) + 0.5 * (eta_sub[j] + 1.0))
            xv, yv = mapping(xi_g, eta_g)
            xs[i, j] = xv
            ys[i, j] = yv
            sx = 0.5 * (xi_sub[i] + 1.0)
            sy = 0.5 * (eta_sub[j] + 1.0)
            j11 = J_vals[1, 1, ix, iy]
            jP1 = J_vals[P, 1, ix, iy]
            j1P = J_vals[1, P, ix, iy]
            jPP = J_vals[P, P, ix, iy]
            js[i, j] = (1 - sx) * (1 - sy) * j11 + sx * (1 - sy) * jP1 +
                       (1 - sx) * sy * j1P + sx * sy * jPP
        end
        last_hm = surface!(
            ax, xs, ys, zeros(size(xs));
            color = js, colormap = colormap, colorrange = crange, shading = NoShading
        )

        # Element boundary curves
        lines!(ax, xs[:, 1], ys[:, 1]; color = :black, linewidth = 1.6)
        lines!(ax, xs[:, end], ys[:, end]; color = :black, linewidth = 1.6)
        lines!(ax, xs[1, :], ys[1, :]; color = :black, linewidth = 1.6)
        lines!(ax, xs[end, :], ys[end, :]; color = :black, linewidth = 1.6)

        # Internal GLL nodes
        scatter!(
            ax, vec(@view metric.x[:, :, ix, iy]), vec(@view metric.y[:, :, ix, iy]);
            color = :white, strokecolor = :black, strokewidth = 1.0, markersize = 5.5
        )
    end
    return last_hm
end

"""
    plot_curvilinear_gcl(data, output_png)

Three-panel visualization of curvilinear coordinate mappings and discrete Geometric
Conservation Law (GCL) satisfaction:
(a) `AnnularSectorMapping2D` spectral mesh (`4 × 4` elements, `P = 4` GLL nodes) colored by `J`,
(b) `ConformalSheathMapping2D` boundary-layer mesh with hyperbolic-sine radial GLL clustering,
(c) discrete GCL metric identity residual `max |D_ξ(J a^ξ) + D_η(J a^η)|` and free-stream
    advection residual `max |RHS(f ≡ 1)|` across `P ∈ {3, 4, 5}` against the `10⁻¹²` contract.
"""
function plot_curvilinear_gcl(data, output_png::String)
    fig = Figure(size = (1280, 450), fontsize = 13)

    # Panel (a): Polar Annulus Mesh + GLL Nodes
    ax1 = Axis(
        fig[1, 1];
        title = "(a) Polar Annulus (4×4 Elements, P = 4)",
        xlabel = "x", ylabel = "y", aspect = DataAspect()
    )
    hm1 = _draw_curvilinear_mesh!(ax1, data.annulus_map, data.annulus_metric; colormap = :viridis)
    Colorbar(fig[1, 2], hm1; label = "Metric Jacobian J", height = Relative(0.82))

    # Panel (b): Conformal Sheath Boundary-Layer Mesh
    ax2 = Axis(
        fig[1, 3];
        title = "(b) Sheath Boundary-Layer Clustering (α = 2.5)",
        xlabel = "x", ylabel = "y", aspect = DataAspect()
    )
    hm2 = _draw_curvilinear_mesh!(
        ax2, data.sheath_map, data.sheath_metric;
        colormap = :plasma, log_jacobian = true
    )
    theta_obs = range(-0.5π, 0.5π, length = 80)
    poly!(
        ax2,
        Point2f[(0.0, 0.0); [Point2f(cos(t), sin(t)) for t in theta_obs]];
        color = (:gray25, 0.85)
    )
    text!(ax2, 0.48, 0.0; text = "R = 1", align = (:center, :center), color = :white, fontsize = 10, font = :bold)
    Colorbar(fig[1, 4], hm2; label = "log₁₀(J)", height = Relative(0.82))

    # Panel (c): GCL & Free-Stream Preservation across P = 3, 4, 5
    Ps = data.Ps
    ax3 = Axis(
        fig[1, 5];
        title = "(c) Discrete GCL & Free-Stream Residuals vs. Degree P",
        xlabel = "GLL nodes per dimension P (polynomial degree p = P − 1)",
        ylabel = "Maximum discrete residual (∞-norm)",
        yscale = log10,
        xticks = (Ps, ["P = $P\n(p = $(P-1))" for P in Ps]),
        yminorgridvisible = true
    )
    ylims!(ax3, 1.0e-16, 1.0e-10)
    xlims!(ax3, 2.4, 5.6)

    # Shaded passing zone below 1e-12 contract
    band!(ax3, [2.4, 5.6], [1.0e-16, 1.0e-16], [1.0e-12, 1.0e-12]; color = (:seagreen, 0.10))
    hlines!(ax3, [1.0e-12]; color = :crimson, linestyle = :dash, linewidth = 2.0)
    text!(
        ax3, 5.5, 1.4e-12;
        text = "10⁻¹² GCL contract gate (broken P≠4 metric gives O(1))",
        color = :crimson, align = (:right, :bottom), fontsize = 10, font = :bold
    )

    w = 0.24
    barplot!(
        ax3, Ps .- w, max.(data.gcl_annulus, 2.0e-16);
        fillto = 1.0e-16, width = w, color = (:seagreen, 0.85), strokecolor = :black, strokewidth = 1.0,
        label = "Polar Annulus: GCL |D_ξ(Ja^ξ) + D_η(Ja^η)|"
    )
    barplot!(
        ax3, Ps, max.(data.gcl_sheath, 2.0e-16);
        fillto = 1.0e-16, width = w, color = (:steelblue, 0.85), strokecolor = :black, strokewidth = 1.0,
        label = "Conformal Sheath: GCL |D_ξ(Ja^ξ) + D_η(Ja^η)|"
    )
    barplot!(
        ax3, Ps .+ w, max.(data.freestream_annulus, 2.0e-16);
        fillto = 1.0e-16, width = w, color = (:darkorange, 0.85), strokecolor = :black, strokewidth = 1.0,
        label = "Free-stream preservation |RHS(f ≡ 1)|"
    )

    for (i, p) in enumerate(Ps)
        r_max = max(data.gcl_annulus[i], data.gcl_sheath[i], data.freestream_annulus[i])
        text!(
            ax3, p, max(r_max, 3.0e-16);
            text = "≤ $(round(r_max; sigdigits = 2))",
            align = (:center, :bottom), offset = (0, 5), fontsize = 10, font = :bold
        )
    end
    axislegend(ax3; position = :lt, labelsize = 9.5, framevisible = true)

    Label(
        fig[0, 1:5],
        "Curvilinear Spectral-Element Mappings & Exact Discrete Geometric Conservation Law (GCL)",
        fontsize = 15, font = :bold
    )

    colsize!(fig.layout, 1, Relative(0.25))
    colsize!(fig.layout, 3, Relative(0.25))
    colsize!(fig.layout, 5, Relative(0.42))
    colgap!(fig.layout, 1, 6)
    colgap!(fig.layout, 2, 18)
    colgap!(fig.layout, 3, 6)
    colgap!(fig.layout, 4, 20)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module PlottingCapabilityRecipes