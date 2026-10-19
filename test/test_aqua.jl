using Test
using Aqua
using VlasovDG

@testset "Aqua.jl" begin
    Aqua.test_all(
        VlasovDG;
        ambiguities = true,
        unbound_args = true,
        undefined_exports = true,
        project_extras = true,
        stale_deps = (ignore = [:GPUArraysCore, :AcceleratedKernels],),
        deps_compat = (check_extras = false, ignore = [:LinearAlgebra]),
        piracies = true
    )
end
