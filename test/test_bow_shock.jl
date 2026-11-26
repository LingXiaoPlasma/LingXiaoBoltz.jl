using Test
using KernelAbstractions
using StaticArrays
using LingXiaoBoltz

@isdefined(include_example) || include(joinpath(@__DIR__, "test_utils.jl"))
const _ExBowShock = include_example("bow_shock.jl")
using ._ExBowShock: setup_bow_shock

@testset "2D Collisionless Bow Shock Rippling Benchmark" begin
    backend = CPU()
    FT = Float64

    @testset "Upstream Oblique Shock Initialization" begin
        Nx, Ny = 8, 4
        nvx, nvy, nvz = 4, 4, 4
        B0 = 1.0
        theta_Bn = π / 4
        ripple_amp = 0.05

        sim = setup_bow_shock(
            backend = backend,
            Nx = Nx,
            Ny = Ny,
            Nv = (nvx, nvy, nvz),
            Lx = 16.0,
            Ly = 8.0,
            B0 = B0,
            theta_Bn = theta_Bn,
            ripple_amp = ripple_amp
        )

        fields = sim.fields

        # 1. Verify magnetic field orientation
        @test all(isapprox.(fields.Bx, B0 * cos(theta_Bn); atol = 1.0e-12))
        @test all(isapprox.(fields.By, B0 * sin(theta_Bn); atol = 1.0e-12))
        @test all(isapprox.(fields.Bz, 0.0; atol = 1.0e-12))

        # 2. Verify transverse density ripple
        n_max = maximum(fields.n)
        n_min = minimum(fields.n)
        @test isapprox(n_max, 1.0 + ripple_amp; atol = 0.02)
        @test isapprox(n_min, 1.0 - ripple_amp; atol = 0.02)

        # 3. Verify supersonic drift
        mean_ux = sum(fields.ux) / length(fields.ux)
        @test mean_ux > 1.0
    end

    @testset "Shock Evolution & Compression Dynamics" begin
        Nx, Ny = 8, 4
        nvx, nvy, nvz = 4, 4, 4
        sim = setup_bow_shock(
            backend = backend,
            Nx = Nx,
            Ny = Ny,
            Nv = (nvx, nvy, nvz),
            stepper = :lowstorage_rk2
        )

        dt = 0.005
        # Advance 5 coupled hybrid steps
        for _ in 1:5
            step!(sim; dt = dt, n_sub = 5, Te = 0.5, periodic = true)
        end

        # Verify numerical stability and physical invariants
        @test all(isfinite, sim.fields.Bx)
        @test all(isfinite, sim.fields.By)
        @test all(isfinite, sim.fields.Bz)
        @test all(isfinite, sim.fields.n)
        @test all(sim.fields.n .> 0.0)
        @test all(isfinite, sim.pool.f)

        # Verify VTK field and VDF outputs
        temp_dir = mktempdir()
        field_file = joinpath(temp_dir, "shock_fields_test")
        saved_field_files = write_vtk_fields(field_file, sim)
        @test !isempty(saved_field_files)
        @test isfile(saved_field_files[1])

        vdf_file = joinpath(temp_dir, "shock_vdf_test")
        saved_vdf_files = write_vtk_vdf(vdf_file, sim, Nx ÷ 2, Ny ÷ 2)
        @test !isempty(saved_vdf_files)
        @test isfile(saved_vdf_files[1])
        rm(temp_dir, recursive = true, force = true)
    end
end
