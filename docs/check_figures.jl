#!/usr/bin/env julia
# docs/check_figures.jl — figure provenance gate.
#
# The figures in docs/src/assets/figures/ are committed rather than regenerated in CI
# (running the demos is expensive). This script verifies provenance via SHA-256 hashes:
#
#   1. every declared figure has a PNG and its SHA-256 matches the manifest;
#   2. the source files listed for that figure are unchanged since it was generated;
#   3. no orphan PNG sits in the directory without a manifest entry;
#   4. test/reference_fingerprints.jl is unchanged — the package's own signal that the
#      numerical results at P = 4 moved.
#
# A failure always names the command that fixes it.
#
# Filesystem-only (SHA + TOML), so it also runs inside test/test_docs.jl.
#
# Run:  julia docs/check_figures.jl
# Exit: 0 = pass, 1 = problems.

include(joinpath(@__DIR__, "figure_manifest.jl"))

const REGENERATE_COMMAND =
    "julia --project=docs/ docs/generate_figures.jl && " *
    "julia --project=docs/ docs/generate_capability_figures.jl"

const REGENERATE_DECK_COMMAND = "julia --project=docs/ docs/generate_deck_figures.jl"

"""
    regenerate_hint(entry) -> String

The command that regenerates *this* figure. The deck figures come from their own generator, so
regenerating "all figures" would be unnecessary work for them.
"""
function regenerate_hint(entry)
    sources = Vector{String}(entry["sources"])
    any(s -> occursin("generate_deck_figures", s), sources) && return REGENERATE_DECK_COMMAND
    return REGENERATE_COMMAND
end

"""
    declared_pngs() -> Vector{String}

PNG file names (without extension) currently present in the figures directory.
"""
function declared_pngs()
    isdir(FIGURES_DIR) || return String[]
    return sort([replace(f, ".png" => "") for f in readdir(FIGURES_DIR) if endswith(f, ".png")])
end

"""
    check_figures() -> Vector{String}

Run all figure checks and return the problems (empty = pass).
"""
function check_figures()
    problems = String[]
    data = read_manifest()
    figures = data["figures"]

    if isempty(figures)
        return ["docs/figures.toml has no entries — run: $REGENERATE_COMMAND"]
    end

    for name in sort(collect(keys(figures)))
        entry = figures[name]
        png = joinpath(FIGURES_DIR, name * ".png")

        if !isfile(png)
            push!(
                problems, "$name: manifest entry exists but $(relpath(png, REPO_ROOT)) is " *
                    "missing — run: $(regenerate_hint(entry))"
            )
            continue
        end

        actual_png = file_sha(png)
        if string(entry["png_sha"]) != actual_png
            push!(
                problems, "$name: PNG hash differs from the manifest (the file was edited or " *
                    "truncated) — run: $REGENERATE_COMMAND"
            )
        end

        sources = Vector{String}(entry["sources"])
        for src in sources
            isfile(repo_path(src)) || push!(
                problems,
                "$name: declared source `$src` no longer exists — update either the figure or " *
                    "the manifest"
            )
        end
        if sources_hash(sources) != string(entry["sources_hash"])
            recorded = get(entry, "source_shas", Dict{String, Any}())
            changed = [
                s for s in sources
                    if !isfile(repo_path(s)) || source_sha(repo_path(s)) != get(recorded, s, "")
            ]
            detail = isempty(changed) ? join(sources, ", ") : join(changed, ", ")
            push!(
                problems, "$name: stale — its inputs changed since it was generated " *
                    "($detail). Re-run: $(regenerate_hint(entry))"
            )
        end
    end

    for png in declared_pngs()
        haskey(figures, png) || push!(
            problems,
            "fig_$png.png has no manifest entry, so nothing guarantees it matches the code — " *
                "add it to the generator and re-run: $REGENERATE_COMMAND"
        )
    end

    recorded = get(data["meta"], "fingerprints_sha", "missing")
    current = source_sha(FINGERPRINT_FILE)
    if recorded != current
        push!(
            problems,
            "test/reference_fingerprints.jl changed since the figures were generated, so the " *
                "numerical results they show may be out of date — re-run: $REGENERATE_COMMAND"
        )
    end

    return problems
end

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_figures()
    if isempty(problems)
        println(
            "check_figures: OK — $(length(read_manifest()["figures"])) figures, " *
                "$(length(declared_pngs())) PNGs, all inputs unchanged"
        )
        exit(0)
    else
        println("check_figures: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
