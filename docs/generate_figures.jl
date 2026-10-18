# Automated figure generation pipeline for VlasovDG.jl documentation
# Executes lightweight verification benchmarks, parses VTK files with ReadVTK,
# and renders publication-quality figures with CairoMakie.

using Pkg
using VlasovDG
using ReadVTK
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
# 1. 2D Collisionless Bow Shock Rippling Benchmark
# ----------------------------------------------------------------------------
println("\n[1/4] Running 2D Collisionless Bow Shock Benchmark...")
tmp_shock = mktempdir()
try
    # Load and run bow shock example
    include(joinpath(@__DIR__, "..", "examples", "bow_shock.jl"))
    run_bow_shock(n_steps = 20, vtk_interval = 20, outdir = tmp_shock)

    fields_vtr = joinpath(tmp_shock, "shock_fields_00020.vtr")
    vdf_vtr = joinpath(tmp_shock, "shock_vdf_00020.vtr")
    out_png = joinpath(FIGURES_DIR, "fig_bow_shock_2d.png")

    println("  Rendering fig_bow_shock_2d.png with CairoMakie...")
    plot_bow_shock(fields_vtr, vdf_vtr, out_png)
    println("  ✓ Successfully generated: ", out_png)
finally
    rm(tmp_shock, recursive = true, force = true)
end

# ----------------------------------------------------------------------------
# 2. GEM Magnetic Reconnection Benchmark
# ----------------------------------------------------------------------------
println("\n[2/4] Running GEM Magnetic Reconnection Benchmark...")
tmp_gem = mktempdir()
try
    include(joinpath(@__DIR__, "..", "examples", "gem_reconnection.jl"))
    run_gem_reconnection(n_steps = 20, vtk_interval = 20, outdir = tmp_gem)

    fields_vtr = joinpath(tmp_gem, "gem_fields_00020.vtr")
    vdf_vtr = joinpath(tmp_gem, "gem_vdf_xline_00020.vtr")
    out_png = joinpath(FIGURES_DIR, "fig_gem_reconnection.png")

    println("  Rendering fig_gem_reconnection.png with CairoMakie...")
    plot_gem_reconnection(fields_vtr, vdf_vtr, out_png)
    println("  ✓ Successfully generated: ", out_png)
finally
    rm(tmp_gem, recursive = true, force = true)
end

# ----------------------------------------------------------------------------
# 3. 3D Global Mini-Magnetosphere Benchmark
# ----------------------------------------------------------------------------
println("\n[3/4] Running 3D Global Mini-Magnetosphere Benchmark...")
tmp_mag = mktempdir()
try
    include(joinpath(@__DIR__, "..", "examples", "mini_magnetosphere_3d.jl"))
    run_mini_magnetosphere_3d(n_steps = 2, vtk_output = true, outdir = tmp_mag)

    fields_vtr = joinpath(tmp_mag, "mini_magnetosphere_3d.vtr")
    out_png = joinpath(FIGURES_DIR, "fig_mini_magnetosphere_3d.png")

    println("  Rendering fig_mini_magnetosphere_3d.png with CairoMakie...")
    plot_mini_magnetosphere_3d(fields_vtr, out_png)
    println("  ✓ Successfully generated: ", out_png)
finally
    rm(tmp_mag, recursive = true, force = true)
end

# ----------------------------------------------------------------------------
# 4. 3D Lunar Wake Cavity Benchmark
# ----------------------------------------------------------------------------
println("\n[4/4] Running 3D Lunar Wake Cavity Benchmark...")
tmp_wake = mktempdir()
try
    include(joinpath(@__DIR__, "..", "examples", "lunar_wake_3d.jl"))
    run_lunar_wake_3d(n_steps = 2, vtk_output = true, outdir = tmp_wake)

    fields_vtr = joinpath(tmp_wake, "lunar_wake_3d.vtr")
    out_png = joinpath(FIGURES_DIR, "fig_lunar_wake_3d.png")

    println("  Rendering fig_lunar_wake_3d.png with CairoMakie...")
    plot_lunar_wake_3d(fields_vtr, out_png)
    println("  ✓ Successfully generated: ", out_png)
finally
    rm(tmp_wake, recursive = true, force = true)
end

println("\n" * "="^75)
println("All documentation demonstration figures generated successfully!")
println("="^75)
