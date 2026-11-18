using Test
using KernelAbstractions
using StaticArrays
using LingXiaoDG

include(joinpath(@__DIR__, "..", "examples", "gem_reconnection.jl"))

@testset "GEM Magnetic Reconnection Benchmark" begin
    backend = CPU()
    FT = Float64

    @testset "Harris Current Sheet Equilibrium & Perturbation Setup" begin
        Nx, Ny = 8, 4
        nvx, nvy, nvz = 4, 4, 4
        sim = setup_gem_reconnection(
            backend = backend,
            Nx = Nx,
            Ny = Ny,
            Nv = (nvx, nvy, nvz),
            Lx = 25.6,
            Ly = 12.8,
            B0 = 1.0,
            lambda = 0.5,
            psi0 = 0.1
        )

        grid, fields, pool, mgr = sim.grid, sim.fields, sim.pool, sim.mgr
        basis = sim.basis

        # 1. Verify Harris density profile at y = 0 (sheet center) vs upstream
        # At y = 0, n_0(0) = nc + nb = 1.0 + 0.2 = 1.2
        # At y = ±Ly/2 = ±6.4, sech(6.4/0.5) ~ 1e-6 => n ~ nb = 0.2
        # Elements 2 & 3 in y bracket y = 0
        n_center = maximum(fields.n)
        n_edge = minimum(fields.n)
        @test isapprox(n_center, 1.2; atol = 0.05)
        @test isapprox(n_edge, 0.2; atol = 0.05)

        # 2. Solenoidal condition: ∇·B ≈ 0
        dBx_dx = zeros(FT, 4, 4, Nx, Ny)
        dBy_dy = zeros(FT, 4, 4, Nx, Ny)
        spatial_derivative_gll_2d_x!(dBx_dx, fields.Bx, basis, grid.dx_inv; periodic = true)
        spatial_derivative_gll_2d_y!(dBy_dy, fields.By, basis, grid.dy_inv; periodic = false)

        divB = @. dBx_dx + dBy_dy
        # Interior divergence is near zero due to exact analytical curl
        @test maximum(abs, divB[:, 2:3, :, 2:3]) < 0.05
    end

    @testset "GEM Time Advancement & Hall Quadrupole Generation" begin
        # Test short evolution and verify Hall quadrupole emergence
        Nx, Ny = 8, 4
        nvx, nvy, nvz = 4, 4, 4
        sim = setup_gem_reconnection(
            backend = backend,
            Nx = Nx,
            Ny = Ny,
            Nv = (nvx, nvy, nvz),
            psi0 = 0.1,
            stepper = :lowstorage_rk2
        )

        dt = 0.005
        # Advance 5 coupled hybrid steps
        for _ in 1:5
            step!(sim; dt = dt, n_sub = 5, Te = 0.5 * (1.0 / 6.0), periodic = false)
        end

        @test all(isfinite, sim.fields.Bx)
        @test all(isfinite, sim.fields.By)
        @test all(isfinite, sim.fields.Bz)
        @test all(isfinite, sim.fields.Ez)
        @test all(isfinite, sim.pool.f)

        # Check for Hall quadrupole generation: out-of-plane Bz field develops
        max_Bz = maximum(abs, sim.fields.Bz)
        @test max_Bz > 1.0e-4

        # Test VTK field and VDF exports
        temp_dir = mktempdir()
        vtk_field_file = joinpath(temp_dir, "gem_fields_test")
        saved_field_files = write_vtk_fields(vtk_field_file, sim)
        @test !isempty(saved_field_files)
        @test isfile(saved_field_files[1])

        vtk_vdf_file = joinpath(temp_dir, "gem_vdf_test")
        saved_vdf_files = write_vtk_vdf(vtk_vdf_file, sim, Nx ÷ 2, Ny ÷ 2)
        @test !isempty(saved_vdf_files)
        @test isfile(saved_vdf_files[1])
        rm(temp_dir, recursive = true, force = true)
    end
end
