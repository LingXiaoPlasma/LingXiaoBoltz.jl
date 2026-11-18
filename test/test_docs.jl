using Test
using REPL

# ==============================================================================
# Documentation integrity gates (Phase 13).
#
# The checks themselves live under docs/ so that the documentation build and
# `Pkg.test()` execute the *same* code:
#
#   docs/check_claims.jl        forbidden claims, degree contract, Verified cells
#   docs/check_pages.jl         api.md module registry, make.jl page registry
#   docs/check_api_coverage.jl  every exported name has a docstring
#
# `include` always evaluates in the enclosing module's global scope, so the
# `const` declarations inside those files are legal even though this file is
# itself included from inside a `@testset`.
#
# The two checks added here (snippets parse, examples reachable) are local to the
# test suite because they only need the repository layout.
# ==============================================================================

const DOCS_CHECK_DIR = joinpath(@__DIR__, "..", "docs")
const DOCS_SRC_DIR = joinpath(DOCS_CHECK_DIR, "src")
const EXAMPLES_DIR = joinpath(@__DIR__, "..", "examples")

include(joinpath(DOCS_CHECK_DIR, "check_claims.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_pages.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_api_coverage.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_tables.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_figures.jl"))

"""
    julia_code_blocks(dir = DOCS_SRC_DIR) -> Vector{NamedTuple}

Every fenced block in the documentation whose info string starts with `julia`. REPL transcripts
(lines starting with `pkg>`) are skipped: they are not Julia code.
"""
function julia_code_blocks(dir = DOCS_SRC_DIR)
    blocks = NamedTuple[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            path = joinpath(root, file)
            rel = replace(relpath(path, dir), '\\' => '/')
            in_block = false
            is_julia = false
            start_line = 0
            buf = String[]
            for (i, line) in enumerate(readlines(path))
                if startswith(lstrip(line), "```")
                    if in_block
                        in_block = false
                        is_julia && push!(
                            blocks,
                            (; file = rel, line = start_line, code = join(buf, '\n'))
                        )
                        buf = String[]
                    else
                        in_block = true
                        info = strip(replace(lstrip(line), "```" => ""; count = 1))
                        is_julia = startswith(info, "julia")
                        start_line = i
                        buf = String[]
                    end
                elseif in_block
                    push!(buf, line)
                end
            end
        end
    end
    return blocks
end

"""
    unparsable_blocks() -> Vector{String}

Documentation snippets that are not valid Julia. A reader who copies one gets a syntax error, which
is the cheapest kind of documentation rot to prevent.
"""
function unparsable_blocks()
    problems = String[]
    for block in julia_code_blocks()
        code = block.code
        # REPL transcripts pasted into a ```julia fence are not code.
        occursin(r"(?m)^\s*pkg>", code) && continue
        isempty(strip(code)) && continue
        try
            Meta.parseall(code)
        catch err
            push!(
                problems, "$(block.file):$(block.line): snippet does not parse — " *
                    sprint(showerror, err)
            )
        end
    end
    return problems
end

"""
    unreferenced_examples() -> Vector{String}

Example scripts that no documentation page and no plan mentions. An orphan script is one nobody will
find, and the first thing to rot.
"""
function unreferenced_examples()
    sources = String[]
    for dir in (DOCS_SRC_DIR, joinpath(dirname(DOCS_SRC_DIR), "..", "plans"))
        isdir(dir) || continue
        for (root, _, files) in walkdir(dir)
            for file in files
                endswith(file, ".md") && push!(sources, read(joinpath(root, file), String))
            end
        end
    end
    readme = joinpath(dirname(DOCS_SRC_DIR), "..", "README.md")
    isfile(readme) && push!(sources, read(readme, String))

    problems = String[]
    for script in readdir(EXAMPLES_DIR)
        endswith(script, ".jl") || continue
        script == "example_utils.jl" && continue
        any(text -> occursin(script, text), sources) ||
            push!(
            problems, "examples/$script is not referenced by any page under docs/src/ " *
                "or by plans/"
        )
    end
    return problems
end

"""
    missing_images(dir = DOCS_SRC_DIR) -> Vector{String}

Markdown image references (`![alt](path)`) that do not resolve. A broken figure link is silent in
the built site, so it needs a gate.
"""
function missing_images(dir = DOCS_SRC_DIR)
    problems = String[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            path = joinpath(root, file)
            rel = replace(relpath(path, dir), '\\' => '/')
            for (i, line) in enumerate(readlines(path))
                for m in eachmatch(r"!\[[^\]]*\]\(([^)\s]+)\)", line)
                    target = m.captures[1]
                    (startswith(target, "http") || startswith(target, "#")) && continue
                    resolved = normpath(joinpath(root, target))
                    isfile(resolved) ||
                        push!(problems, "$rel:$i: image `$target` does not exist")
                end
            end
        end
    end
    return problems
end

@testset "Documentation Integrity" begin
    @testset "Claims match the code" begin
        problems = check_claims()
        isempty(problems) || foreach(p -> @error("claim audit", p), problems)
        @test isempty(problems)
    end

    @testset "API and page registry" begin
        problems = check_pages()
        isempty(problems) || foreach(p -> @error("registry", p), problems)
        @test isempty(problems)
    end

    @testset "Exported names are documented" begin
        problems = @test_logs (:info, "docstring coverage") check_api_coverage()
        isempty(problems) || foreach(p -> @error("docstring coverage", p), problems)
        @test isempty(problems)
        @test length(exported_names()) ≥ 150   # guards against a silently broken lookup
    end

    @testset "Experimental (b) and internal symbols are not exported" begin
        top_exports = Set(exported_names())
        for submod in (
                LingXiaoDG.CFLAlleviation,
                LingXiaoDG.Collisions,
                LingXiaoDG.MultiSpecies,
                LingXiaoDG.Curvilinear,
                LingXiaoDG.IMEX,
            )
            sub_exports = [n for n in names(submod) if Base.isexported(submod, n) && n !== nameof(submod)]
            @test isempty(intersect(top_exports, sub_exports))
        end
        for internal_sym in (
                :activate_halo_blocks!, :prune_empty_blocks!, :reorder_and_compact_blocks!,
                :create_field_workspace, :collision_workspace!, :collision_cell_map!,
            )
            @test !(internal_sym in top_exports)
        end
        @test all(s -> !endswith(String(s), "_kernel!"), top_exports)
    end

    @testset "Documentation snippets parse" begin
        problems = unparsable_blocks()
        isempty(problems) || foreach(p -> @error("snippet", p), problems)
        @test isempty(problems)
        @test length(julia_code_blocks()) ≥ 20   # guards against an empty scan
    end

    @testset "Examples are reachable from the docs" begin
        problems = unreferenced_examples()
        isempty(problems) || foreach(p -> @error("example", p), problems)
        @test isempty(problems)
    end

    @testset "Every published number has a source" begin
        problems = check_tables()
        isempty(problems) || foreach(p -> @error("tables", p), problems)
        @test isempty(problems)
    end

    @testset "Committed figures match the code" begin
        problems = check_figures()
        isempty(problems) || foreach(p -> @error("figure", p), problems)
        @test isempty(problems)
        @test length(read_manifest()["figures"]) ≥ 16   # guards against an empty manifest
    end

    @testset "Source hashes are line-ending independent" begin
        mktempdir() do dir
            lf, crlf = joinpath(dir, "lf.jl"), joinpath(dir, "crlf.jl")
            write(lf, "a = 1\nb = 2\n")
            write(crlf, "a = 1\r\nb = 2\r\n")
            @test source_sha(lf) == source_sha(crlf)
            @test file_sha(lf) != file_sha(crlf)          # PNGs keep the raw byte hash
        end
    end

    @testset "Embedded images exist" begin
        problems = missing_images()
        isempty(problems) || foreach(p -> @error("image", p), problems)
        @test isempty(problems)
    end
end
