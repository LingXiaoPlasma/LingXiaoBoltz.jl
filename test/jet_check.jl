# ==============================================================================
# Advisory JET type-stability check (Phase 11, Milestone 41)
#
# This script is intentionally NOT part of `runtests.jl`: KernelAbstractions
# macro expansions produce a large amount of unavoidable JET noise, so the
# check runs as its own non-blocking CI job until a stable allowlist exists.
#
# Run locally with:
#   julia --project -e 'using Pkg; Pkg.add("JET")'
#   julia --project test/jet_check.jl
# ==============================================================================

using VlasovDG
using KernelAbstractions
using JET

# Entry points that must remain inference-clean. Each is called through a
# wrapper with concrete argument types so JET analyses the user-facing path
# rather than an abstract signature.
function _check_simulation_construction()
    return Simulation(
        KernelAbstractions.CPU();
        dim = 1, Nx = 4, Nv = 2, FT = Float64, FTF = Float64, P = 4
    )
end

function _check_step(sim)
    return step!(sim)
end

function main()
    report = JET.report_package(VlasovDG; toplevel_logger = nothing)
    n_reports = length(JET.get_reports(report))
    println("JET reports for VlasovDG: ", n_reports)

    sim = _check_simulation_construction()
    JET.@test_opt _check_step(sim)
    return n_reports
end

main()
