using Documenter
using DocumenterVitepress
using VlasovDG

# Ensure benchmark demonstration figures exist before building docs
figures_dir = joinpath(@__DIR__, "src", "assets", "figures")
if get(ENV, "GENERATE_DOCS_FIGURES", "false") == "true" || !isdir(figures_dir) || isempty(readdir(figures_dir))
    @info "Generating live documentation figures with ReadVTK.jl and CairoMakie.jl..."
    include(joinpath(@__DIR__, "generate_figures.jl"))
end

makedocs(;
    modules = [VlasovDG],
    authors = "Hongyang Zhou <hyzhou@umich.edu> and contributors",
    repo = "https://github.com/henry2004y/VlasovDG.jl",
    sitename = "VlasovDG.jl",
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "https://github.com/henry2004y/VlasovDG.jl",
        devbranch = "main",
        devurl = "dev",
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "Support Matrix" => "support_matrix.md",
        "Degree and Basis" => "degree_and_basis.md",
        "Electron Closures & Collisions" => "electron_and_collisions.md",
        "Mathematical Formulation" => "mathematical_formulation.md",
        "Numerical Verification" => "numerical_verification.md",
        "Interactive Tutorials & Demos" => [
            "Velocity Space Gyration" => "demos/velocity_rotation.md",
            "Circularly Polarized Alfvén Wave" => "demos/alfven_wave.md",
            "1D Hybrid Shock Tube" => "demos/shock_tube.md",
            "2D Lunar Wake & Waves" => "demos/flow_past_obstacle_2d.md",
            "2D Planetary Magnetosphere" => "demos/magnetosphere_2d.md",
            "GEM Magnetic Reconnection" => "demos/gem_reconnection.md",
            "Kinetic Landau Damping" => "demos/landau_damping.md",
            "Two-Stream Instability" => "demos/two_stream.md",
            "2D Collisionless Bow Shock" => "demos/bow_shock.md",
            "3D Lunar Wake" => "demos/lunar_wake_3d.md",
            "3D Mini-Magnetosphere" => "demos/mini_magnetosphere_3d.md",
        ],
        "CFL Alleviation & Steppers" => "cfl_alleviation.md",
        "Spatial AMR & Scaling" => "spatial_amr_scaling.md",
        "3D Space Physics & Obstacles" => "space_physics_obstacles.md",
        "Multi-Species Plasmas" => "multispecies.md",
        "Distributed MPI" => "distributed_mpi.md",
        "Curvilinear & IMEX" => "curvilinear_imex.md",
        "Visualization & I/O" => "visualization.md",
        "Physical Validations" => "physical_validations.md",
        "Computational Performance" => "performance.md",
        "API Reference" => "api.md",
    ],
    warnonly = [:missing_docs, :cross_references],
)

deploydocs(;
    repo = "github.com/henry2004y/VlasovDG.jl.git",
    target = "build",
    branch = "gh-pages",
    devbranch = "main",
    push_preview = true,
)
