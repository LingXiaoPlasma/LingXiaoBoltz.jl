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

    @testset "Aqua QA" begin
        include("test_aqua.jl")
    end
end
