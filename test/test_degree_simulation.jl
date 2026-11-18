using Test
using LingXiaoDG
using KernelAbstractions

# ==============================================================================
# End-to-end degree-parametric simulations (Phase 11, Milestone 39)
# ==============================================================================

@testset "Degree-Parametric Simulation" begin
    backend = CPU()

    for P in (3, 5)
        sim = Simulation(
            backend; dim = 1, Nx = 4, Nv = 4, x_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64, FTF = Float64, P = P, cfl = 0.2,
            periodic_x = true, periodic_v = true
        )
        @test size(sim.pool.f, 1) == P
        @test size(sim.fields.n, 1) == P
        @test length(sim.basis.ξ) == P

        fill!(sim.pool.f, 1.0e-3)
        mass0 = sum(sim.pool.f)
        for _ in 1:4
            step!(sim)
        end
        @test sum(sim.pool.f) ≈ mass0 rtol = 1.0e-12
        @test all(isfinite, Array(sim.pool.f))
    end

    for P in (3, 5)
        sim = Simulation(
            backend; dim = 2, Nx = 3, Ny = 3, Nv = 3,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64, FTF = Float64, P = P, cfl = 0.2,
            periodic_x = true, periodic_y = true, periodic_v = true
        )
        @test size(sim.pool.f, 1) == P
        @test size(sim.pool.f, 5) == P
        @test size(sim.fields.n, 1) == P
        @test size(sim.fields.n, 2) == P

        fill!(sim.pool.f, 1.0e-3)
        mass0 = sum(sim.pool.f)
        for _ in 1:4
            step!(sim)
        end
        @test sum(sim.pool.f) ≈ mass0 rtol = 1.0e-12
        @test all(isfinite, Array(sim.pool.f))
    end

    # 3D3V Vlasov RHS, fused stage and moment kernels are degree-specialized too, so a
    # uniform state must stay uniform (no spurious flow) and conserve mass for every P.
    for P in (3, 4, 5)
        sim3 = Simulation(
            backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2,
            x_bounds = (0.0, 0.5), y_bounds = (0.0, 0.5), z_bounds = (0.0, 0.5),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = Float64, FTF = Float64, P = P, cfl = 0.1,
            periodic_x = true, periodic_y = true, periodic_z = true, periodic_v = true
        )
        @test size(sim3.pool.f, 1) == P
        @test size(sim3.fields.n, 3) == P
        @test length(sim3.basis.ξ) == P

        sim3.pool.f .= 0.1
        mass0 = sum(sim3.pool.f)
        for _ in 1:2
            step!(sim3; dt = 1.0e-3)
        end
        @test isapprox(sum(sim3.pool.f), mass0; rtol = 1.0e-12)
        @test all(isfinite, Array(sim3.pool.f))
        @test maximum(abs, Array(sim3.fields.ux)) < 1.0e-10
    end
end
