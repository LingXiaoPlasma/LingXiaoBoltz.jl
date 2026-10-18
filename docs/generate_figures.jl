# Automated figure generation pipeline for VlasovDG.jl documentation
# Executes fast, focused physical demonstrations and renders publication-quality
# figures with CairoMakie for the interactive tutorials.

using Pkg
using VlasovDG
using CairoMakie

include(joinpath(@__DIR__, "plotting.jl"))
using .PlottingRecipes

const FIGURES_DIR = joinpath(@__DIR__, "src", "assets", "figures")
mkpath(FIGURES_DIR)

println("="^75)
println("VlasovDG.jl Documentation Figure Generation Pipeline")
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
# 3. Demonstration 3: 1D Collisionless Hybrid Shock Tube
# ----------------------------------------------------------------------------
println("\n[3/4] Running Demonstration 3: 1D Collisionless Hybrid Shock Tube...")
include(joinpath(@__DIR__, "..", "examples", "demo_shock_tube.jl"))
res_st = run_demo_shock_tube(t_end = 0.2, dt = 0.005)
out_st = joinpath(FIGURES_DIR, "fig_demo_shock_tube.png")
println("  Rendering fig_demo_shock_tube.png with CairoMakie...")
plot_demo_shock_tube(res_st, out_st)
println("  ✓ Successfully generated: ", out_st)

# ----------------------------------------------------------------------------
# 4. Demonstration 4: 2D Supersonic Plasma Flow Past Obstacle
# ----------------------------------------------------------------------------
println("\n[4/4] Running Demonstration 4: 2D Supersonic Plasma Flow Past Obstacle...")
include(joinpath(@__DIR__, "..", "examples", "demo_flow_past_obstacle_2d.jl"))
res_obs = run_demo_flow_past_obstacle_2d(t_end = 0.015)
out_obs = joinpath(FIGURES_DIR, "fig_demo_obstacle_2d.png")
println("  Rendering fig_demo_obstacle_2d.png with CairoMakie...")
plot_demo_obstacle_2d(res_obs, out_obs)
println("  ✓ Successfully generated: ", out_obs)

println("\n" * "="^75)
println("Figure generation pipeline completed successfully!")
println("All 4 demonstration figures generated in $(FIGURES_DIR)")
println("="^75)
