using Test
using KernelAbstractions
using LingXiaoBoltz

@testset "Low-Storage 2-Register Integrator" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "Zero RHS Allocation in Low-Storage Mode" begin
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT,
            low_storage = true
        )
        @test length(pool.rhs) == 0
        @test size(pool.rhs) == (0, 0, 0, 0, 0)
        @test length(pool.f) > 0
        @test length(pool.f0) > 0
    end

    @testset "Constant Preservation & Mass Conservation" begin
        sim = Simulation(
            backend;
            Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT,
            stepper = :lowstorage_rk2,
            low_storage = true,
            periodic_x = true,
            periodic_v = true
        )

        @test length(sim.pool.rhs) == 0

        # Initialize uniform distribution
        sim.pool.f .= 1.0
        copyto!(sim.pool.f0, sim.pool.f)

        m0 = compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr)
        @test m0 > 0.0

        for _ in 1:5
            step!(sim; dt = 0.005)
        end

        m1 = compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr)
        @test isapprox(m1, m0; atol = 1.0e-12, rtol = 1.0e-12)
        @test maximum(abs.(sim.pool.f .- 1.0)) < 1.0e-12
    end

    @testset "Positivity Preservation under Pure Vlasov Advection" begin
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 8, Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT,
            periodic_x = true,
            periodic_v = true,
            low_storage = true
        )

        # Set constant velocity drift fields
        fields.Ex .= 0.1
        fields.Ey .= 0.0
        fields.Ez .= 0.0
        fields.By .= 0.0
        fields.Bz .= 0.5

        # Initialize localized Gaussian bump
        @. pool.f = 0.0
        pool.f[:, :, :, :, 1] .= 2.0
        copyto!(pool.f0, pool.f)

        m0 = compute_total_mass(pool, basis, grid, mgr)

        dt = 0.005
        for _ in 1:10
            ssp_rk2_lowstorage_vlasov_step!(pool, fields, basis, grid, mgr; dt = dt, use_limiter = true)
        end

        # Positivity strictly preserved
        @test minimum(pool.f) >= -1.0e-14

        # Mass strictly conserved by DG + Zhang-Shu limiter
        m1 = compute_total_mass(pool, basis, grid, mgr)
        @test isapprox(m1, m0; atol = 1.0e-12, rtol = 1.0e-12)
    end

    @testset "Sparse Grid Compatibility in Low-Storage Mode" begin
        sim_sparse = Simulation(
            backend;
            Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT,
            sparse = true,
            stepper = :lowstorage_rk2,
            low_storage = true
        )
        @test length(sim_sparse.pool.rhs) == 0
        @test sim_sparse.mgr.n_active > 0

        # Initialize distribution
        sim_sparse.pool.f .= 0.05
        copyto!(sim_sparse.pool.f0, sim_sparse.pool.f)

        step!(sim_sparse; dt = 0.005)

        @test sim_sparse.step == 1
        @test sim_sparse.t > 0.0
        @test all(isfinite, sim_sparse.pool.f)
        @test minimum(sim_sparse.pool.f) >= -1.0e-14
    end
end
