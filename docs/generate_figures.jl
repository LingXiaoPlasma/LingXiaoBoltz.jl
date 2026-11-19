# Automated figure generation pipeline for LingXiaoDG.jl documentation
# Executes fast, focused physical demonstrations and renders publication-quality
# figures with CairoMakie for the interactive tutorials.

using Pkg
using LingXiaoDG
using CairoMakie

include(joinpath(@__DIR__, "plotting.jl"))
using .PlottingRecipes

# `figure_manifest.jl` defines FIGURES_DIR, the manifest path and the hashing helpers, and is
# shared with docs/generate_capability_figures.jl and docs/check_figures.jl.
include(joinpath(@__DIR__, "figure_manifest.jl"))
mkpath(FIGURES_DIR)

println("="^75)
println("LingXiaoDG.jl Documentation Figure Generation Pipeline")
println("Target output directory: ", FIGURES_DIR)
println("="^75)

# ----------------------------------------------------------------------------
# 1. Demonstration 1: Velocity Space Gyration & Distribution Rotation
# ----------------------------------------------------------------------------
println("\n[1/4] Running Demonstration 1: Velocity Space Gyration...")
include(joinpath(@__DIR__, "..", "examples", "demo_velocity_rotation.jl"))
res_rot = run_demo_velocity_rotation()
out_rot = joinpath(FIGURES_DIR, "fig_demo_velocity_rotation.png")
println("  Rendering fig_demo_velocity_rotation.png with CairoMakie...")
plot_demo_velocity_rotation(res_rot, out_rot)
println("  ✓ Successfully generated: ", out_rot)

# ----------------------------------------------------------------------------
# 2. Demonstration 2: Circularly Polarized Alfvén Wave Propagation
# ----------------------------------------------------------------------------
println("\n[2/4] Running Demonstration 2: Circularly Polarized Alfvén Wave...")
include(joinpath(@__DIR__, "..", "examples", "demo_alfven_wave.jl"))
res_alf = run_demo_alfven_wave(t_end = 0.2, dt = 0.0035)
out_alf = joinpath(FIGURES_DIR, "fig_demo_alfven_wave.png")
println("  Rendering fig_demo_alfven_wave.png with CairoMakie...")
plot_demo_alfven_wave(res_alf, out_alf)
println("  ✓ Successfully generated: ", out_alf)

# ----------------------------------------------------------------------------
# 3. Demonstration 3: Canonical 1D Shock Tubes (Sod HD & Brio–Wu MHD)
# ----------------------------------------------------------------------------
println("\n[3/11] Running Demonstration 3: Sod (HD, γ = 1.4) & Brio–Wu (MHD, γ = 2.0) Shock Tubes...")
include(joinpath(@__DIR__, "..", "examples", "demo_shock_tube.jl"))
res_st = run_demo_shock_tube()
out_st = joinpath(FIGURES_DIR, "fig_demo_shock_tube.png")
println("  Rendering fig_demo_shock_tube.png with CairoMakie...")
plot_demo_shock_tube(res_st, out_st)
println("  ✓ Successfully generated: ", out_st)

# ----------------------------------------------------------------------------
# 4. Demonstration 4: 2D Supersonic Solar Wind Flow Past the Moon
# ----------------------------------------------------------------------------
println("\n[4/8] Running Demonstration 4: 2D Supersonic Solar Wind Flow Past the Moon...")
include(joinpath(@__DIR__, "..", "examples", "demo_flow_past_obstacle_2d.jl"))
res_obs = run_demo_flow_past_obstacle_2d(n_steps = 15, dt = 0.006, eta = 0.008, n_floor = 0.08, n_sub = 8)
out_obs = joinpath(FIGURES_DIR, "fig_demo_obstacle_2d.png")
println("  Rendering fig_demo_obstacle_2d.png with CairoMakie...")
plot_demo_obstacle_2d(res_obs, out_obs)
println("  ✓ Successfully generated: ", out_obs)

# ----------------------------------------------------------------------------
# 5. Demonstration 5: Collisionless Kinetic Landau Damping
# ----------------------------------------------------------------------------
println("\n[5/8] Running Demonstration 5: Kinetic Landau Damping...")
include(joinpath(@__DIR__, "..", "examples", "demo_landau_damping.jl"))
res_ld = run_demo_landau_damping()
out_ld = joinpath(FIGURES_DIR, "fig_demo_landau_damping.png")
println("  Rendering fig_demo_landau_damping.png with CairoMakie...")
plot_demo_landau_damping(res_ld, out_ld)
println("  ✓ Successfully generated: ", out_ld)

# ----------------------------------------------------------------------------
# 6. Demonstration 6: Counter-Streaming Beam (Two-Stream) Instability
# ----------------------------------------------------------------------------
println("\n[6/8] Running Demonstration 6: Two-Stream Instability...")
include(joinpath(@__DIR__, "..", "examples", "demo_two_stream.jl"))
res_ts = run_demo_two_stream()
out_ts = joinpath(FIGURES_DIR, "fig_demo_two_stream.png")
println("  Rendering fig_demo_two_stream.png with CairoMakie...")
plot_demo_two_stream(res_ts, out_ts)
println("  ✓ Successfully generated: ", out_ts)

# ----------------------------------------------------------------------------
# 7. Benchmark 1: GEM Magnetic Reconnection Challenge
# ----------------------------------------------------------------------------
println("\n[7/8] Running Benchmark 1: GEM Magnetic Reconnection Challenge...")
include(joinpath(@__DIR__, "..", "examples", "gem_reconnection.jl"))
gem_tmp = mktempdir()
sim_gem = run_gem_reconnection(n_steps = 20, vtk_interval = 20, outdir = gem_tmp)
out_gem = joinpath(FIGURES_DIR, "fig_gem_reconnection.png")
println("  Rendering 2-panel fig_gem_reconnection.png with CairoMakie...")
plot_gem_reconnection(
    joinpath(gem_tmp, "gem_fields_00020.vtr"),
    out_gem
)
println("  ✓ Successfully generated: ", out_gem)
rm(gem_tmp, recursive = true, force = true)

# ----------------------------------------------------------------------------
# 8. Benchmark 2: 2D Collisionless Bow Shock Rippling
# ----------------------------------------------------------------------------
println("\n[8/8] Running Benchmark 2: 2D Collisionless Bow Shock Rippling...")
include(joinpath(@__DIR__, "..", "examples", "bow_shock.jl"))
shock_tmp = mktempdir()
sim_shock = run_bow_shock(n_steps = 10, vtk_interval = 10, outdir = shock_tmp)
out_shock = joinpath(FIGURES_DIR, "fig_bow_shock_2d.png")
println("  Rendering fig_bow_shock_2d.png with CairoMakie...")
plot_bow_shock(
    joinpath(shock_tmp, "shock_fields_00010.vtr"),
    joinpath(shock_tmp, "shock_vdf_00010.vtr"),
    out_shock
)
println("  ✓ Successfully generated: ", out_shock)
rm(shock_tmp, recursive = true, force = true)

# ----------------------------------------------------------------------------
# 9. Benchmark 3: 2D Planetary Magnetosphere & Day-Side Reconnection
# ----------------------------------------------------------------------------
println("\n[9/11] Running Benchmark 3: 2D Planetary Magnetosphere...")
include(joinpath(@__DIR__, "..", "examples", "magnetosphere_2d.jl"))
data_mag = run_magnetosphere_2d(n_steps = 30, Nx = 16, Ny = 12, Nv = (2, 2, 2), radius = 0.65, dipole_moment = 2.2, u_inflow = 1.4, B_imf = -0.4)
out_mag = joinpath(FIGURES_DIR, "fig_magnetosphere_2d.png")
println("  Rendering 4-panel fig_magnetosphere_2d.png with CairoMakie...")
plot_magnetosphere_2d(data_mag, out_mag; R_obstacle = data_mag.radius)
println("  ✓ Successfully generated: ", out_mag)

# ----------------------------------------------------------------------------
# 10. Benchmark 4: 3D Global Mini-Magnetosphere
# ----------------------------------------------------------------------------
println("\n[10/11] Running Benchmark 4: 3D Global Mini-Magnetosphere...")
include(joinpath(@__DIR__, "..", "examples", "mini_magnetosphere_3d.jl"))
mag3d_tmp = mktempdir()
sim_mag3d = run_mini_magnetosphere_3d(n_steps = 10, vtk_interval = 10, outdir = mag3d_tmp)
out_mag3d = joinpath(FIGURES_DIR, "fig_mini_magnetosphere_3d.png")
println("  Rendering fig_mini_magnetosphere_3d.png with CairoMakie...")
plot_mini_magnetosphere_3d(sim_mag3d.vtk_files[end], out_mag3d; R_obstacle = 1.0)
println("  ✓ Successfully generated: ", out_mag3d)
rm(mag3d_tmp, recursive = true, force = true)

# ----------------------------------------------------------------------------
# 11. Benchmark 5: 3D Lunar Wake Cavity
# ----------------------------------------------------------------------------
println("\n[11/11] Running Benchmark 5: 3D Lunar Wake Cavity...")
include(joinpath(@__DIR__, "..", "examples", "lunar_wake_3d.jl"))
wake3d_tmp = mktempdir()
sim_wake3d = run_lunar_wake_3d(n_steps = 10, vtk_interval = 10, outdir = wake3d_tmp)
out_wake3d = joinpath(FIGURES_DIR, "fig_lunar_wake_3d.png")
println("  Rendering fig_lunar_wake_3d.png with CairoMakie...")
plot_lunar_wake_3d(sim_wake3d.vtk_files[end], out_wake3d; R_moon = 1.0)
println("  ✓ Successfully generated: ", out_wake3d)
rm(wake3d_tmp, recursive = true, force = true)

println("\n" * "="^75)
println("Figure generation pipeline completed successfully!")
println("All 11 figures generated in $(FIGURES_DIR)")
println("="^75)

# ----------------------------------------------------------------------------
# Provenance manifest
#
# CI does not regenerate these figures; it checks the hashes in docs/figures.toml
# instead. Recording the inputs here is what makes that check meaningful.
# ----------------------------------------------------------------------------
const FIGURE_SOURCES = Dict(
    "fig_demo_velocity_rotation" => (
        ["examples/demo_velocity_rotation.jl"], "run_demo_velocity_rotation()",
    ),
    "fig_demo_alfven_wave" => (
        ["examples/demo_alfven_wave.jl"], "run_demo_alfven_wave(t_end = 0.2, dt = 0.0035)",
    ),
    "fig_demo_shock_tube" => (
        ["examples/demo_shock_tube.jl"], "run_demo_shock_tube()",
    ),
    "fig_demo_obstacle_2d" => (
        ["examples/demo_flow_past_obstacle_2d.jl"],
        "run_demo_flow_past_obstacle_2d(n_steps = 15, dt = 0.006, eta = 0.008, n_floor = 0.08, n_sub = 8)",
    ),
    "fig_demo_landau_damping" => (
        ["examples/demo_landau_damping.jl"], "run_demo_landau_damping()",
    ),
    "fig_demo_two_stream" => (
        ["examples/demo_two_stream.jl"], "run_demo_two_stream()",
    ),
    "fig_gem_reconnection" => (
        ["examples/gem_reconnection.jl"], "run_gem_reconnection(n_steps = 20, vtk_interval = 20)",
    ),
    "fig_bow_shock_2d" => (
        ["examples/bow_shock.jl"], "run_bow_shock(n_steps = 10, vtk_interval = 10)",
    ),
    "fig_magnetosphere_2d" => (
        ["examples/magnetosphere_2d.jl"],
        "run_magnetosphere_2d(n_steps = 30, Nx = 16, Ny = 12, Nv = (2, 2, 2), radius = 0.65, dipole_moment = 2.2, u_inflow = 1.4, B_imf = -0.4)",
    ),
    "fig_mini_magnetosphere_3d" => (
        ["examples/mini_magnetosphere_3d.jl"], "run_mini_magnetosphere_3d(n_steps = 10, vtk_interval = 10)",
    ),
    "fig_lunar_wake_3d" => (
        ["examples/lunar_wake_3d.jl"], "run_lunar_wake_3d(n_steps = 10, vtk_interval = 10)",
    ),
)

println("\nRecording provenance in $(basename(FIGURE_MANIFEST)) ...")
recorded = Dict{String, Any}()
for name in sort(collect(keys(FIGURE_SOURCES)))
    sources, params = FIGURE_SOURCES[name]
    record_figure!(
        recorded, name, vcat(sources, ["docs/plotting.jl", "docs/generate_figures.jl"]),
        params
    )
end
write_manifest!(recorded; generated_by = "docs/generate_figures.jl")
