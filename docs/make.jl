using Documenter
using DocumenterVitepress
using VlasovDG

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
        "Mathematical Formulation" => "mathematical_formulation.md",
        "CFL Alleviation & Steppers" => "cfl_alleviation.md",
        "Spatial AMR & Scaling" => "spatial_amr_scaling.md",
        "3D Space Physics & Obstacles" => "space_physics_obstacles.md",
        "Visualization & I/O" => "visualization.md",
        "Benchmarks" => "benchmarks.md",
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
