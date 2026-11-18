using Test
using Aqua
using LingXiaoDG

@testset "Aqua.jl" begin
    Aqua.test_all(
        LingXiaoDG;
        ambiguities = true,
        unbound_args = true,
        undefined_exports = true,
        project_extras = true,
        stale_deps = true,
        deps_compat = (check_extras = false, ignore = [:LinearAlgebra]),
        piracies = true
    )
end
