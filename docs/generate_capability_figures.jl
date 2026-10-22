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

using VlasovDG
using CairoMakie

include(joinpath(@__DIR__, "plotting.jl"))
using .PlottingRecipes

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
println("VlasovDG.jl capability figure generation")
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
    record_figure!(figures, name, vcat(sources, ["docs/plotting.jl",
            "docs/generate_capability_figures.jl"]), params)
    push!(recorded, name)
    println("  ✓ ", relpath(out, REPO_ROOT))
    return out
end

# ---------------------------------------------------------------------------
# 1. Degree sweep — what P costs at a fixed grid
# ---------------------------------------------------------------------------
emit!("fig_degree_sweep", "measure_degree(P) for P in (3, 4, 5)",
    ["examples/demo_degree.jl"]) do
    results = [DemoDegree.measure_degree(P) for P in (3, 4, 5)]
    plot_degree_sweep(results, joinpath(FIGURES_DIR, "fig_degree_sweep.png"))
end

# ---------------------------------------------------------------------------
# 2. CGL mirror force — discrete tensor divergence vs the analytic identity
# ---------------------------------------------------------------------------
emit!("fig_cgl_mirror_force", "mirror_force_relative_error(N) for N in (8, 16, 32)",
    ["examples/demo_electron_cgl.jl"]) do
    Ns = [8, 16, 32]
    errors = [DemoElectronCGL.mirror_force_relative_error(N) for N in Ns]
    plot_cgl_mirror_force(Ns, errors, joinpath(FIGURES_DIR, "fig_cgl_mirror_force.png"))
end

# ---------------------------------------------------------------------------
# 3. Coulomb relaxation — equipartition and entropy production
# ---------------------------------------------------------------------------
emit!("fig_coulomb_relaxation", "relaxation_trace(nsteps = 200)",
    ["examples/demo_coulomb_relaxation.jl"]) do
    trace = DemoCoulomb.relaxation_trace(; nsteps = 200)
    plot_coulomb_relaxation(trace, joinpath(FIGURES_DIR, "fig_coulomb_relaxation.png"))
end

# ---------------------------------------------------------------------------
# 4. Multi-species velocities — charge-weighted vs mass-weighted
# ---------------------------------------------------------------------------
emit!("fig_multispecies_velocities", "build_mixture() + compute_multispecies_moments_3d!",
    ["examples/demo_multispecies_3d.jl"]) do
    grid, fields, state = DemoMultiSpecies.build_mixture()
    ubulk = (similar(fields.n), similar(fields.n), similar(fields.n))
    compute_multispecies_moments_3d!(fields, state, DemoMultiSpecies.MS_BASIS, grid; ubulk)
    i = CartesianIndex(2, 2, 2, 1, 1, 1)
    data = (
        u_charge = fields.ux[i],
        u_charge_y = fields.uy[i],
        u_mass = ubulk[1][i],
        u_mass_y = ubulk[2][i],
    )
    data = merge(data, (; ratio = abs(data.u_charge) / abs(data.u_mass)))
    plot_multispecies_velocities(data, joinpath(FIGURES_DIR, "fig_multispecies_velocities.png"))
end

# ---------------------------------------------------------------------------
# 5. Curvilinear GCL — the metric identity must not depend on the degree
# ---------------------------------------------------------------------------
emit!("fig_curvilinear_gcl", "verify_gcl_metric_invariants_2d on a polar annulus for P = 3, 4, 5",
    ["src/Curvilinear.jl"]) do
    Ps = [3, 4, 5]
    residuals = Float64[]
    for P in Ps
        basis = gll_basis(Val(P), Float64)
        map = AnnularSectorMapping2D(r_min = 1.0, r_max = 4.0, theta_min = 0.0, theta_max = 0.5π)
        metric = compute_curvilinear_metric_2d(map, 4, 4, basis)
        res_x, res_y = verify_gcl_metric_invariants_2d(metric, basis)
        push!(residuals, max(res_x, res_y))
    end
    plot_curvilinear_gcl(Ps, residuals, joinpath(FIGURES_DIR, "fig_curvilinear_gcl.png"))
end

write_manifest!(figures; generated_by = "docs/generate_capability_figures.jl")

println("\n" * "="^75)
println("Generated $(length(recorded)) capability figures: ", join(sort(recorded), ", "))
println("="^75)
