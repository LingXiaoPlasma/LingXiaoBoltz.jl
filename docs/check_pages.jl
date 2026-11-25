#!/usr/bin/env julia
# docs/check_pages.jl — page- and module-registry gate.
#
# Two structural invariants that are otherwise only visible by reading two files
# side by side:
#
#   1. the `@autodocs` module list in docs/src/api.md equals the set of submodules
#      `src/LingXiaoBoltz.jl` actually includes;
#   2. every page under docs/src/ is registered in docs/make.jl, and every page
#      registered there exists.
#
# Filesystem-only, so this can be `include`d from test/test_docs.jl as well as run
# standalone.
#
# Run:  julia docs/check_pages.jl
# Exit: 0 = pass, 1 = problems (all printed).

const _PAGES_DIR = @__DIR__
const _REPO_ROOT = dirname(_PAGES_DIR)
const _SRC_ROOT = joinpath(_REPO_ROOT, "src")
const _DOCS_SRC = joinpath(_PAGES_DIR, "src")

"""
    documented_modules(path = "docs/src/api.md") -> Vector{String}

Submodule names listed in the `@autodocs` block, without the `LingXiaoBoltz.` prefix.
The root module itself is skipped.
"""
function documented_modules(path = joinpath(_DOCS_SRC, "api.md"))
    text = read(path, String)
    m = match(r"```@autodocs\s*\n\s*Modules\s*=\s*\[(.*?)\]"s, text)
    m === nothing && error("no `@autodocs ... Modules = [...]` block found in $path")
    mods = String[]
    for raw in split(m.captures[1], ',')
        entry = strip(raw)
        isempty(entry) && continue
        entry == "LingXiaoBoltz" && continue
        startswith(entry, "LingXiaoBoltz.") || continue
        push!(mods, entry[(length("LingXiaoBoltz.") + 1):end])
    end
    return sort(mods)
end

"""
    source_modules(path = "src/LingXiaoBoltz.jl") -> Vector{String}

Submodules included by the root module, taken from its `using .Name` lines rather than
from the file names: `include("Simulation.jl")` brings in `SimulationModule`, and the
mapping is not always one-to-one. `PrecompileWorkload.jl` is included as plain code (no
`using .PrecompileWorkload`), so it is correctly not a submodule.
"""
function source_modules(path = joinpath(_SRC_ROOT, "LingXiaoBoltz.jl"))
    text = read(path, String)
    return sort(unique([m.captures[1] for m in eachmatch(r"^using \.([A-Za-z0-9_]+)\s*$"m, text)]))
end

"""
    registered_pages(path = "docs/make.jl") -> Vector{String}

Every `"...md"` string inside the `pages = [...]` block.
"""
function registered_pages(path = joinpath(_PAGES_DIR, "make.jl"))
    text = read(path, String)
    start = findfirst("pages = [", text)
    start === nothing && error("no `pages = [` block found in $path")
    block = text[first(start):end]
    pages = [m.captures[1] for m in eachmatch(r"\"([^\"]+\.md)\"", block)]
    return sort(pages)
end

"""
    existing_pages(dir = "docs/src") -> Vector{String}

Every markdown file under `docs/src/`, relative to `docs/src/`.
"""
function existing_pages(dir = _DOCS_SRC)
    pages = String[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            push!(pages, replace(relpath(joinpath(root, file), dir), '\\' => '/'))
        end
    end
    return sort(pages)
end

"""
    check_api_modules() -> Vector{String}

Problem list for the `@autodocs` module registry.
"""
function check_api_modules()
    problems = String[]
    documented = documented_modules()
    actual = source_modules()
    for name in setdiff(actual, documented)
        push!(
            problems, "module `LingXiaoBoltz.$name` is included by `src/LingXiaoBoltz.jl` but missing " *
                "from the `@autodocs` list in docs/src/api.md"
        )
    end
    for name in setdiff(documented, actual)
        push!(
            problems, "module `LingXiaoBoltz.$name` is listed in docs/src/api.md but is not a " *
                "submodule of `src/LingXiaoBoltz.jl`"
        )
    end
    return problems
end

"""
    check_page_registry() -> Vector{String}

Problem list for the `make.jl` page registry.
"""
function check_page_registry()
    problems = String[]
    registered = registered_pages()
    existing = existing_pages()
    for page in setdiff(existing, registered)
        push!(problems, "page `docs/src/$page` exists but is not registered in docs/make.jl")
    end
    for page in setdiff(registered, existing)
        push!(problems, "page `$page` is registered in docs/make.jl but docs/src/$page does not exist")
    end
    dup = [p for p in unique(registered) if count(==(p), registered) > 1]
    for page in dup
        push!(problems, "page `$page` is registered more than once in docs/make.jl")
    end
    return problems
end

"""
    check_pages() -> Vector{String}

Run both registry checks (empty = pass).
"""
check_pages() = vcat(check_api_modules(), check_page_registry())

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_pages()
    if isempty(problems)
        println(
            "check_pages: OK — $(length(source_modules())) submodules documented," *
                " $(length(existing_pages())) pages registered"
        )
        exit(0)
    else
        println("check_pages: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
