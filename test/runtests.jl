using Test
using VlasovDG

@testset "VlasovDG.jl Test Suite" begin
    @testset "Normalization" begin
        include("test_normalization.jl")
    end

    @testset "Basis & Quadrature" begin
        include("test_basis.jl")
    end

    @testset "Grids & Memory Pool" begin
        include("test_grids.jl")
    end

    @testset "Zhang-Shu Limiter" begin
        include("test_limiter.jl")
    end

    @testset "Free-Stream Preservation" begin
        include("test_freestream.jl")
    end

    @testset "Solid-Body Gyration" begin
        include("test_gyration.jl")
    end

    @testset "Aqua QA" begin
        include("test_aqua.jl")
    end
end
