#!/usr/bin/env julia
# docs/check_api_coverage.jl — exported-symbol docstring coverage gate.
#
# Every name exported by `LingXiaoBoltz` must resolve to a docstring, or be listed in
# `docs/api_allowlist.txt` with a justification comment. The allowlist may only
# shrink: `ALLOWLIST_CEILING` is the hard cap enforced here, and the point of the
# gate is that a newly exported symbol cannot land undocumented.
#
# Run:   julia --project=. docs/check_api_coverage.jl           # gate
#        julia --project=. docs/check_api_coverage.jl --list    # list missing
# Exit:  0 = pass, 1 = uncovered symbols outside the allowlist, or the allowlist
#        exceeds the ceiling.

using LingXiaoBoltz

const ALLOWLIST_CEILING = 20
const ALLOWLIST_PATH = joinpath(@__DIR__, "api_allowlist.txt")

"""
    exported_names() -> Vector{Symbol}

All exported names of `LingXiaoBoltz`.
"""
exported_names() = sort([n for n in names(LingXiaoBoltz) if Base.isexported(LingXiaoBoltz, n)])

"""
    undocumented() -> Vector{Symbol}

Exported names with no docstring attached.

The lookup goes through `Base.Docs.doc` rather than `Base.Docs.meta(LingXiaoBoltz)`, because most exports
are *re-exports* of symbols documented in a submodule (`BasisGLL`, `Collisions`, …); `meta` on the
root module would report every one of them as undocumented. An undocumented binding renders as the
"No documentation found" Markdown stub, which is what the string test detects.
"""
function undocumented()
    return [n for n in exported_names() if !has_docstring(n)]
end

has_docstring(name::Symbol) = !occursin(
    "No documentation found",
    lowercase(string(Base.Docs.doc(Base.Docs.Binding(LingXiaoBoltz, name))))
)

"""
    read_allowlist(path) -> Vector{Symbol}

Parse `name  # justification`. A bare name with no comment is itself a defect.
"""
function read_allowlist(path = ALLOWLIST_PATH)
    isfile(path) || return Symbol[]
    names = Symbol[]
    for line in readlines(path)
        stripped = strip(line)
        (isempty(stripped) || startswith(stripped, "#")) && continue
        m = match(r"^([A-Za-z_][A-Za-z0-9_!]*)\s*#\s*(\S.*)$", stripped)
        m === nothing &&
            error("malformed allowlist entry (needs `name # justification`): \"$stripped\"")
        push!(names, Symbol(m.captures[1]))
    end
    return names
end

"""
    explicit_docs_symbols(path = "docs/src/api.md") -> Vector{Symbol}

Every symbol named inside an `@docs` block of the API page. Documenter resolves these eagerly, so a
single missing docstring breaks the build with an unhelpful message; checking them here names the
symbol instead.
"""
function explicit_docs_symbols(path = joinpath(@__DIR__, "src", "api.md"))
    text = read(path, String)
    syms = Symbol[]
    for block in eachmatch(r"```@docs\s*\n(.*?)```"s, text)
        for line in split(block.captures[1], '\n')
            entry = strip(line)
            (isempty(entry) || startswith(entry, "#")) && continue
            # Only bare identifiers are supported here; signatures belong in the docstring.
            occursin(r"^[A-Za-z_][A-Za-z0-9_!]*$", entry) || continue
            push!(syms, Symbol(entry))
        end
    end
    return syms
end

"""
    check_api_coverage() -> Vector{String}

Return the list of problems (empty = pass).
"""
function check_api_coverage()
    problems = String[]
    covered = exported_names()
    missing = undocumented()
    allow = read_allowlist()

    length(allow) > ALLOWLIST_CEILING && push!(
        problems,
        "api_allowlist.txt has $(length(allow)) entries, ceiling is $ALLOWLIST_CEILING"
    )

    unaccounted = setdiff(missing, allow)
    for n in unaccounted
        push!(problems, "exported without a docstring and not allowlisted: `$n`")
    end
    for n in setdiff(allow, missing)
        push!(problems, "allowlisted but already documented (remove it): `$n`")
    end

    for n in explicit_docs_symbols()
        if !(n in covered)
            push!(problems, "`@docs` in api.md names `$n`, which is not an exported symbol")
        elseif !has_docstring(n)
            push!(problems, "`@docs` in api.md names `$n`, which has no docstring")
        end
    end

    total = length(covered)
    n_doc = total - length(missing)
    @info "docstring coverage" covered = n_doc total = total allowlisted = length(allow)
    return problems
end

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_api_coverage()
    if "--list" in ARGS
        println("undocumented exported names ($(length(undocumented()))):")
        foreach(n -> println("  ", n), undocumented())
        println("\nexported: $(length(exported_names()))")
        exit(0)
    elseif isempty(problems)
        println(
            "check_api_coverage: OK — $(length(exported_names()) - length(undocumented()))" *
                " of $(length(exported_names())) exported names documented," *
                " $(length(read_allowlist())) allowlisted"
        )
        exit(0)
    else
        println("check_api_coverage: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
