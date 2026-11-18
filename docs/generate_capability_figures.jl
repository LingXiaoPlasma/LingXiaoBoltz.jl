# docs/generate_capability_figures.jl — figures for the Phase 13 capability guides.
#
# Companion to docs/generate_figures.jl: that script covers the tutorial/benchmark demos, this one
# covers the six capability pages added in Phase 13 (degree, electron closure, collisions,
# multi-species, curvilinear). Both write into the same provenance manifest
# (docs/figures.toml), so docs/check_figures.jl sees one list.
#
# These figures are CHEAP (≈25 s total, mostly the degree sweep): they plot diagnostics the demos
# already compute, they do not re-run a production benchmark. That is deliberate — it keeps the
# regeneration loop short enough that a maintainer will actually run it.
#
# Run: julia --project=docs/ docs/generate_capability_figures.jl

using LingXiaoDG
using LingXiaoDG.Curvilinear
using CairoMakie

include(joinpath(@__DIR__, "plotting_capabilities.jl"))
using .PlottingCapabilityRecipes

include(joinpath(@__DIR__, "figure_manifest.jl"))

# The demos are included inside their own modules so that their `main()` entry points and helper
# names cannot clash with each other or with this script.
module DemoDegree
    include(joinpath(@__DIR__, "..", "examples", "demo_degree.jl"))
end

module DemoElectronCGL
    include(joinpath(@__DIR__, "..", "examples", "demo_electron_cgl.jl"))
end

module DemoCoulomb
    include(joinpath(@__DIR__, "..", "examples", "demo_coulomb_relaxation.jl"))
end

module DemoMultiSpecies
    include(joinpath(@__DIR__, "..", "examples", "demo_multispecies_3d.jl"))
end

mkpath(FIGURES_DIR)
println("="^75)
println("LingXiaoDG.jl capability figure generation")
println("Target: ", FIGURES_DIR)
println("="^75)

figures = Dict{String, Any}()
recorded = String[]

"""
    emit!(thunk, name, params, sources)

Compute the data, render the PNG, record provenance. `thunk` is first so that the call sites read
as `emit!(name, params, sources) do ... end` — Julia passes a `do` block as the first argument.
"""
function emit!(thunk, name, params, sources)
    println("\n[$name]")
    thunk()
    out = joinpath(FIGURES_DIR, name * ".png")
    isfile(out) || error("figure $name did not produce $out")
    record_figure!(
        figures, name, vcat(
            sources, [
                "docs/plotting_capabilities.jl",
                "docs/generate_capability_figures.jl",
            ]
        ), params
    )
    push!(recorded, name)
    println("  ✓ ", relpath(out, REPO_ROOT))
    return out
end

# ---------------------------------------------------------------------------
# 1. Degree sweep — what P buys in spectral accuracy vs what it costs
# ---------------------------------------------------------------------------
emit!(
    "fig_degree_sweep", "measure_degree(P) for P in (3, 4, 5)",
    ["examples/demo_degree.jl"]
) do
    results = [DemoDegree.measure_degree(P) for P in (3, 4, 5)]
    plot_degree_sweep(results, joinpath(FIGURES_DIR, "fig_degree_sweep.png"))
end

# ---------------------------------------------------------------------------
# 2. CGL mirror force — spatial mirror profile + spectral convergence
# ---------------------------------------------------------------------------
emit!(
    "fig_cgl_mirror_force", "mirror_force_profile(N) for N in (8, 16, 32, 64)",
    ["examples/demo_electron_cgl.jl"]
) do
    Ns = [8, 16, 32, 64]
    profiles = [DemoElectronCGL.mirror_force_profile(N) for N in Ns]
    data = (;
        Ns,
        errors = [p.rel_err for p in profiles],
        prof_coarse = profiles[1],
        prof_fine = profiles[2],
    )
    plot_cgl_mirror_force(data, joinpath(FIGURES_DIR, "fig_cgl_mirror_force.png"))
end

# ---------------------------------------------------------------------------
# 3. Coulomb relaxation — equipartition, H-theorem, and velocity marginals
# ---------------------------------------------------------------------------
emit!(
    "fig_coulomb_relaxation", "relaxation_trace(nsteps = 200)",
    ["examples/demo_coulomb_relaxation.jl"]
) do
    trace = DemoCoulomb.relaxation_trace(; nsteps = 200)
    plot_coulomb_relaxation(trace, joinpath(FIGURES_DIR, "fig_coulomb_relaxation.png"))
end

# ---------------------------------------------------------------------------
# 4. Multi-species velocities — phase-space distributions & mixture sweep
# ---------------------------------------------------------------------------
emit!(
    "fig_multispecies_velocities", "multispecies_velocity_study()",
    ["examples/demo_multispecies_3d.jl"]
) do
    data = DemoMultiSpecies.multispecies_velocity_study()
    plot_multispecies_velocities(data, joinpath(FIGURES_DIR, "fig_multispecies_velocities.png"))
end

# ---------------------------------------------------------------------------
# 5. Curvilinear GCL — physical GLL meshes + metric & free-stream residuals
# ---------------------------------------------------------------------------
emit!(
    "fig_curvilinear_gcl", "verify_gcl_metric_invariants_2d + verify_freestream_curvilinear_2d for P = 3, 4, 5",
    ["src/numerics/Curvilinear.jl"]
) do
    Ps = [3, 4, 5]
    annulus_map = AnnularSectorMapping2D(r_min = 1.0, r_max = 4.0, theta_min = 0.0, theta_max = 0.5π)
    sheath_map = ConformalSheathMapping2D(R_obs = 1.0, R_outer = 4.0, alpha = 2.5, theta_min = -0.5π, theta_max = 0.5π)

    gcl_annulus = Float64[]
    gcl_sheath = Float64[]
    freestream_annulus = Float64[]
    for P in Ps
        basis = gll_basis(Val(P), Float64)
        m_ann = compute_curvilinear_metric_2d(annulus_map, 4, 4, basis)
        m_sh = compute_curvilinear_metric_2d(sheath_map, 4, 6, basis)
        push!(gcl_annulus, max(verify_gcl_metric_invariants_2d(m_ann, basis)...))
        push!(gcl_sheath, max(verify_gcl_metric_invariants_2d(m_sh, basis)...))
        push!(freestream_annulus, verify_freestream_curvilinear_2d(m_ann, basis, 1.0, 0.5))
    end
    basis4 = gll_basis(Val(4), Float64)
    data = (;
        Ps,
        annulus_map,
        annulus_metric = compute_curvilinear_metric_2d(annulus_map, 4, 4, basis4),
        sheath_map,
        sheath_metric = compute_curvilinear_metric_2d(sheath_map, 4, 6, basis4),
        gcl_annulus,
        gcl_sheath,
        freestream_annulus,
    )
    plot_curvilinear_gcl(data, joinpath(FIGURES_DIR, "fig_curvilinear_gcl.png"))
end

write_manifest!(figures; generated_by = "docs/generate_capability_figures.jl")

println("\n" * "="^75)
println("Generated $(length(recorded)) capability figures: ", join(sort(recorded), ", "))
println("="^75)
