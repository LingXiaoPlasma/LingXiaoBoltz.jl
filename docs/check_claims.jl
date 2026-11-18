#!/usr/bin/env julia
# docs/check_claims.jl — documentation claim audit.
#
# Three independent checks, all filesystem-based so that this file can be
# `include`d from `test/test_docs.jl` as well as run standalone:
#
#   1. no forbidden phrasing anywhere under docs/src/ (support_matrix.md is the
#      audit's own dictionary and is exempt);
#   2. the degree contract published in support_matrix.md equals the node counts
#      for which kernels are actually instantiated in src/;
#   3. every row of every table in support_matrix.md carries a non-empty
#      `Verified:` cell (a CI job, a test file, `local-only`, or an explicit
#      `n/a — reason`).
#
# Run:  julia --project=docs/ docs/check_claims.jl
# Exit: 0 = pass, 1 = at least one problem (all problems are printed).

const _DOCS_DIR = @__DIR__
const _DOC_SRC = joinpath(_DOCS_DIR, "src")
const _REPO = dirname(_DOCS_DIR)
const _SRC_DIR = joinpath(_REPO, "src")

# ---------------------------------------------------------------------------
# 1. Forbidden phrasing
# ---------------------------------------------------------------------------

# Each entry is (regex, what to write instead). The replacement strings live
# here, next to the rule, so fixing a hit is mechanical.
const FORBIDDEN = Tuple{Regex, String}[
    (
        r"arbitrary[-\s]degree"i,
        "degree-parameterised, P ∈ {2,3,4,5} (support_matrix.md §1)",
    ),
    (
        r"zero[-\s]allocation"i,
        "allocation independent of grid size and degree (performance.md §5)",
    ),
    (
        r"still\s+four[-\s]node"i,
        "`P = 4`-typed, naming the symbol (support_matrix.md §1)",
    ),
    (
        r"batched[^.\n]{0,40}Gram"i,
        "the conservative projection solve (not implemented on device — support_matrix.md §2)",
    ),
    (
        r"launch[-\s]configuration\s+helpers"i,
        "not implemented (support_matrix.md §2)",
    ),
    (
        r"device\s+reductions"i,
        "not implemented (support_matrix.md §2)",
    ),
]

# `support_matrix.md` §5 tabulates the forbidden phrases themselves; scanning it
# would flag the dictionary.
const CLAIM_SCAN_EXEMPT = ("support_matrix.md",)

"""
    check_forbidden_phrases() -> Vector{String}

Return one problem string per forbidden phrase found under `docs/src/`.
"""
function check_forbidden_phrases()
    problems = String[]
    for (root, _, files) in walkdir(_DOC_SRC)
        for file in files
            endswith(file, ".md") || continue
            path = joinpath(root, file)
            rel = relpath(path, _DOC_SRC)
            any(rel == e || endswith(rel, e) for e in CLAIM_SCAN_EXEMPT) && continue
            for (i, line) in enumerate(readlines(path))
                for (re, instead) in FORBIDDEN
                    m = match(re, line)
                    m === nothing && continue
                    push!(
                        problems,
                        "$(rel):$(i): forbidden claim \"$(m.match)\"\n" *
                            "      write instead: $instead"
                    )
                end
            end
        end
    end
    return problems
end

# ---------------------------------------------------------------------------
# 2. Degree contract
# ---------------------------------------------------------------------------

const CONTRACT_MARKER = r"<!--\s*DEGREE_CONTRACT:\s*([0-9,\s]+)\s*-->"

"""
    parse_degree_contract(path) -> Vector{Int}

Read the machine-readable `DEGREE_CONTRACT` marker from `support_matrix.md`.
"""
function parse_degree_contract(path = joinpath(_DOC_SRC, "support_matrix.md"))
    text = read(path, String)
    m = match(CONTRACT_MARKER, text)
    m === nothing && error("no DEGREE_CONTRACT marker found in $path")
    return sort(unique(parse.(Int, split(strip(m.captures[1]), ","))))
end

"""
    instantiated_degrees() -> Vector{Int}

Node counts for which the Vlasov kernels are emitted. These are the parse-time
macro invocations `@_vlasov_*_kernels P` in the three kernel files; a `P` that
is not instantiated there does not exist at runtime.
"""
function instantiated_degrees(src_dir = _SRC_DIR)
    degrees = Set{Int}()
    for file in ("KernelsVlasov.jl", "KernelsVlasov2D.jl", "KernelsVlasov3D.jl")
        kpath = joinpath(src_dir, "kernels", file)
        path = isfile(kpath) ? kpath : joinpath(src_dir, file)
        isfile(path) || continue
        for line in readlines(path)
            m = match(r"^@_vlasov_\w+_kernels\s+(\d+)\s*$", strip(line))
            m === nothing || push!(degrees, parse(Int, m.captures[1]))
        end
    end
    return sort(collect(degrees))
end

"""
    check_degree_contract() -> Vector{String}

The published contract must equal the instantiated degrees, and `P = 6` must
appear in neither.
"""
function check_degree_contract()
    problems = String[]
    published = parse_degree_contract()
    actual = instantiated_degrees()
    isempty(actual) && return ["no kernel instantiations found under $(_SRC_DIR)"]
    published == actual || push!(
        problems,
        "degree contract mismatch: support_matrix.md publishes $(published), " *
            "src/ instantiates $(actual)"
    )
    6 in published && push!(
        problems,
        "P = 6 is published as supported; the degree ceiling is P ≤ 5"
    )
    6 in actual && push!(problems, "P = 6 kernels are instantiated but must not be")
    return problems
end

# ---------------------------------------------------------------------------
# 3. Verified cells in the support matrix
# ---------------------------------------------------------------------------

"""
    check_verified_cells(path) -> Vector{String}

Every table in the support matrix must have a `Verified` column, and every data
row must fill it so that every published capability cites its verification source.
"""
function check_verified_cells(path = joinpath(_DOC_SRC, "support_matrix.md"))
    problems = String[]
    lines = readlines(path)
    i = 1
    while i <= length(lines)
        is_table_row(lines[i]) || (i += 1; continue)
        header = split_cells(lines[i])
        verified_col = findfirst(c -> occursin("Verified", c), header)
        # Tables without a Verified column (e.g. the vocabulary table) are
        # reference tables and are checked by nothing.
        if verified_col === nothing
            i += 1
            continue
        end
        j = i + 2  # skip header + separator
        while j <= length(lines) && is_table_row(lines[j])
            cells = split_cells(lines[j])
            if verified_col > length(cells) || isempty(strip(cells[verified_col]))
                push!(
                    problems, "$(relpath(path, _DOC_SRC)):$(j): row has an empty " *
                        "`Verified:` cell → \"$(strip(lines[j]))\""
                )
            end
            j += 1
        end
        i = j
    end
    return problems
end

is_table_row(line::AbstractString) = startswith(strip(line), "|")
split_cells(line::AbstractString) = split(strip(line), '|'; keepempty = true)[begin:(end - 1)]

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

"""
    check_claims() -> Vector{String}

Run all claim checks and return the list of problems (empty = pass).
"""
function check_claims()
    return vcat(check_forbidden_phrases(), check_degree_contract(), check_verified_cells())
end

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_claims()
    if isempty(problems)
        println("check_claims: OK — 0 problems")
        exit(0)
    else
        println("check_claims: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
